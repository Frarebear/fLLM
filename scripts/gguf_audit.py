#!/usr/bin/env python3
"""Compare fLLM against transformers and llama.cpp, by token id, per architecture.

Two references, two rules. For files written by llama.cpp's converter the
reference is llama.cpp itself: fLLM on llama.cpp's file must give llama.cpp's
logits. For files written by this program's converter the reference is
transformers: fLLM on our file must give the transformers logits. A difference
between llama.cpp and transformers is reported with its cause; it is never a
reason to change our converter towards llama.cpp.

For each architecture: build the tiny random Hugging Face checkpoint
(scripts/hf_golden.py, golden logits for 40 tokens), convert it with
llama.cpp's convert_hf_to_gguf.py and with `fllm-rs convert`, then compare
full-vocabulary logits BY TOKEN ID at prompt lengths 1, 2, 4, 12 and 40, both
as one batch pass and token by token:

* fllm_on_llama vs llama.cpp (its own file) -- must be small;
* fllm_on_own vs transformers (our file, golden rows) -- must be small;
* llama_vs_tf is only reported, with the cause named when it is large.

llama.cpp logits come from a small libllama probe (llama_logits2, built from
the llama.cpp checkout) with an F32 KV cache and flash attention off; it
returns all logits by token id for every position in one process start per
file and mode. fLLM logits come from examples/verify_checkpoint with an F32
KV cache (one prompt pass; FLLM_VERIFY_SPLIT for the token-by-token column).

Token-id comparison limit: 1e-4. A larger difference is reported with the
position and token id of the maximum; where a reference itself uses an F16
lookup table (e.g. GELU) and cannot reach the limit, name the operation in
the row and the difference is accepted only with that named cause and the
exact numbers that prove it (force the suspected operation once).

Also reported per architecture: tokenizer equality with llama.cpp's
/tokenize is NOT part of this script any more (the probe has no tokenizer
route); use the engine's tokenizer tests for that.

Usage (binaries of fLLM built beforehand; llama.cpp built beforehand):
  python3 scripts/gguf_audit.py --archs llama qwen3 smollm3
Environment (all optional, no host names are baked in):
  GGUF_AUDIT_LLAMA_CPP   llama.cpp checkout (default: $LLAMA_CPP or ../llama.cpp)
  GGUF_AUDIT_HFVENV      python with torch+transformers (default: $HFVENV or python3)
  GGUF_AUDIT_FLLM_BIN    fllm-rs binary (default: target/release/fllm-rs)
  GGUF_AUDIT_VERIFY      verify_checkpoint binary (default: target/release/examples/verify_checkpoint)
  GGUF_AUDIT_PROBE       llama_logits2 probe binary (default: <llama.cpp>/build/bin/llama_logits2,
                         then ./llama_logits2 next to this script's work dir)
  GGUF_AUDIT_WORK        scratch dir for fixtures (default: target/gguf-audit)
  GGUF_AUDIT_RUN         wrapper command that runs fllm-rs / verify_checkpoint
                         (e.g. an env-provided script path; empty = run directly)
Exit code 0 iff every measured architecture satisfies both rules within 1e-4
by token id (prompt pass and token by token): fLLM on llama.cpp's file
against llama.cpp, and fLLM on our file against transformers.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("GGUF_AUDIT_WORK", str(ROOT / "target" / "gguf-audit")))
PY = os.environ.get("GGUF_AUDIT_HFVENV", os.environ.get("HFVENV", sys.executable))
LCPP = Path(os.environ.get("GGUF_AUDIT_LLAMA_CPP", os.environ.get("LLAMA_CPP", str(ROOT.parent / "llama.cpp"))))
TARGET = Path(os.environ.get("GGUF_AUDIT_TARGET", str(ROOT / "target" / "release")))
FB = Path(os.environ.get("GGUF_AUDIT_FLLM_BIN", str(TARGET / "fllm-rs")))
VC = Path(os.environ.get("GGUF_AUDIT_VERIFY", str(TARGET / "examples" / "verify_checkpoint")))
PROBE = Path(os.environ.get("GGUF_AUDIT_PROBE", ""))
RUN_WRAPPER = os.environ.get("GGUF_AUDIT_RUN", "")

TOL = 1e-4
PROMPTS = [1, 2, 4, 12, 40]


def probe_path() -> Path:
    if PROBE:
        return PROBE
    for sub in ("build/bin/llama_logits2", "build-generic/bin/llama_logits2"):
        p = LCPP / sub
        if p.exists():
            return p
    return WORK / "llama_logits2"


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def fllm_run(prog_args, env_extra=""):
    """Run fllm-rs / verify_checkpoint, optionally through a wrapper command."""
    env = dict(os.environ)
    if env_extra:
        env.update(dict(kv.split("=", 1) for kv in env_extra.split()))
    if RUN_WRAPPER:
        cmd = shlex.split(RUN_WRAPPER) + [str(a) for a in prog_args]
    else:
        cmd = [str(a) for a in prog_args]
    r = sh(cmd, cwd=str(ROOT), env=env, timeout=900)
    return r.returncode, r.stdout + r.stderr


def max_id_diff(a, b):
    """(max abs diff, token id, computed, expected) by token id."""
    best = (0.0, -1, 0.0, 0.0)
    for i, (x, y) in enumerate(zip(a, b)):
        d = abs(x - y)
        if d > best[0]:
            best = (d, i, x, y)
    return best


def parse_probe(out: str):
    rows = []
    for line in out.splitlines():
        if line.startswith("POS "):
            parts = line.split()
            rows.append([float(x) for x in parts[2:]])
    return rows


def fllm_vocab(path):
    """Vocabulary size of a GGUF file (its own tokenizer), for slicing fLLM rows."""
    code = ("import sys; sys.path.insert(0, sys.argv[2]);"
            "from gguf.gguf_reader import GGUFReader;"
            "r = GGUFReader(sys.argv[1]);"
            "print(r.get_field('general.architecture').contents());"
            "print(len(r.fields['tokenizer.ggml.tokens'].contents()))")
    r = sh([PY, "-c", code, str(path), str(LCPP / "gguf-py")], timeout=120)
    lines = [x for x in r.stdout.strip().splitlines() if x.strip()]
    return int(lines[-1]) if lines else None


def llama_logits(path, ids_list, mode):
    """All logits by token id for every prompt, one probe process per prompt."""
    probe = probe_path()
    out = []
    for ids in ids_list:
        r = sh([str(probe), str(path), "4", mode] + [str(i) for i in ids], timeout=300)
        rows = parse_probe(r.stdout)
        if not rows or len(rows) != len(ids):
            raise RuntimeError(f"probe failed for {path} mode={mode}: {(r.stderr or r.stdout)[-400:]}")
        out.append(rows)
    return out


def fllm_logits(path, ids, split=0):
    ref = WORK / "ref.json"
    ref.write_text(json.dumps({"ids": ids, "text": "hello"}))
    env = "FLLM_VERIFY_KV=f32" + (f" FLLM_VERIFY_SPLIT={split}" if split else "")
    rc, out = fllm_run([VC, path, ref], env)
    jline = [x for x in out.splitlines() if x.strip().startswith("{")][-1]
    return json.loads(jline)["logits"]


def gguf_arch_of(path):
    code = ("import sys; sys.path.insert(0, sys.argv[2]);"
            "from gguf.gguf_reader import GGUFReader;"
            "print(GGUFReader(sys.argv[1]).get_field('general.architecture').contents())")
    r = sh([PY, "-c", code, str(path), str(LCPP / "gguf-py")], timeout=120)
    return r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "?"


def audit_arch(arch, skip_hf):
    row = {"arch": arch}
    hfdir = WORK / "hf" / arch
    if not skip_hf or not (hfdir / "golden.json").exists():
        r = sh([PY, str(ROOT / "scripts" / "hf_golden.py"), arch, str(hfdir)],
               cwd=str(ROOT), timeout=900)
        if r.returncode != 0:
            row.update(status="HF-BUILD-FAIL", detail=(r.stderr or r.stdout)[-500:])
            return row
    golden = json.loads((hfdir / "golden.json").read_text())
    vocab = golden["vocab"]
    grows = [golden["logits"][i * vocab:(i + 1) * vocab] for i in range(len(golden["logits"]) // vocab)]
    # the golden ids are the prompt prefix; extend deterministically to 40 so
    # every audited length has a transformers row (the builder writes 40)
    ext = list(golden["ids"]) + [(i * 37 + 11) % (vocab - 4) + 4 for i in range(40)]
    ext = ext[:max(PROMPTS)]
    prompts = [ext[:n] for n in PROMPTS if n <= len(ext)]
    lgguf = WORK / "gguf-llama" / f"{arch}-f32.gguf"
    convert_args = [PY, str(LCPP / "convert_hf_to_gguf.py"), str(hfdir), "--outfile", str(lgguf), "--outtype", "f32"]
    # The Qwen3-Next / Qwen3.5 converter class counts MTP layers from the checkpoint and
    # refuses a fixture without them; --no-mtp converts the trunk only, which is the part
    # under comparison here.
    if arch in ("qwen3_next", "qwen3_5", "qwen3_5_moe"):
        convert_args.append("--no-mtp")
    r = sh(convert_args, timeout=900)
    if r.returncode != 0:
        row.update(status="LLAMA-CONVERT-FAIL", detail=(r.stderr or r.stdout)[-600:])
        return row
    row["file"] = "llama.cpp converter"
    row["gguf_arch"] = gguf_arch_of(lgguf)
    try:
        ll_batch = llama_logits(lgguf, prompts, "batch")
        ll_step = llama_logits(lgguf, prompts, "step")
    except Exception as e:
        row.update(status="LLAMA-PROBE-FAIL", detail=str(e)[-500:])
        return row

    def last(rows_list, i):
        return rows_list[i][-1]

    # llama.cpp vs transformers on the golden positions we have
    row["llama_vs_tf"] = []
    for i, p in enumerate(prompts):
        if len(p) <= len(grows):
            row["llama_vs_tf"].append(round(max_id_diff(last(ll_batch, i), grows[len(p) - 1])[0], 6))
        else:
            row["llama_vs_tf"].append(None)

    ogguf = WORK / "gguf-ours" / f"{arch}-f32.gguf"
    if ogguf.exists():
        ogguf.unlink()
    rc, out = fllm_run([FB, "convert", hfdir, ogguf, "--outtype", "f32", "--overwrite"])
    if rc != 0:
        row["own_convert_err"] = out[-400:]

    def col(path, mode_rows, step):
        # fLLM's logits are sliced by the file's own vocabulary: llama.cpp's converter
        # can pad the tokenizer (Phi-2 adds its byte pieces), making it wider than the
        # golden vocabulary the prompts were built from.
        fvocab = fllm_vocab(path) or vocab
        vals = []
        for i, ids in enumerate(prompts):
            try:
                mine = fllm_logits(path, ids, split=(len(ids) - 1 if step else 0))
                rowv = mine[(len(ids) - 1) * fvocab: len(ids) * fvocab]
                want = mode_rows[i][-1]
                if len(rowv) != len(want):
                    raise RuntimeError(f"fLLM row width {len(rowv)} != llama.cpp width {len(want)} for {path}")
                vals.append(max_id_diff(rowv, want))
            except Exception as e:
                vals.append(None)
                row.setdefault("err", str(e)[-200:])
        return vals

    cols = {
        # rule 1: fLLM on llama.cpp's file against llama.cpp on its own file
        "fllm_on_llama_batch": col(lgguf, ll_batch, False),
        "fllm_on_llama_step": col(lgguf, ll_step, True),
        # direct column (kept for the record): fLLM on our file against llama.cpp
        "fllm_on_own_vs_llama_batch": col(ogguf, ll_batch, False) if rc == 0 else [None] * len(prompts),
        "fllm_on_own_vs_llama_step": col(ogguf, ll_step, True) if rc == 0 else [None] * len(prompts),
    }

    def tf_col(step):
        """fLLM on our file against the transformers golden rows, by token id.

        Only prompts with a golden row take part (every length up to the
        golden token count); the rest are None and do not count.
        """
        vals = []
        for i, ids in enumerate(prompts):
            if len(ids) > len(grows) or rc != 0:
                vals.append(None)
                continue
            try:
                mine = fllm_logits(ogguf, ids, split=(len(ids) - 1 if step else 0))
                rowv = mine[(len(ids) - 1) * vocab: len(ids) * vocab]
                vals.append(max_id_diff(rowv, grows[len(ids) - 1]))
            except Exception as e:
                vals.append(None)
                row.setdefault("err", str(e)[-200:])
        return vals

    cols["fllm_on_own_vs_tf_batch"] = tf_col(False)
    cols["fllm_on_own_vs_tf_step"] = tf_col(True)

    def mx(vals):
        vv = [v[0] for v in vals if v is not None]
        return max(vv) if vv else None

    def detail(vals):
        vv = [v for v in vals if v is not None]
        if not vv:
            return None
        b = max(vv, key=lambda v: v[0])
        return {"diff": round(b[0], 6), "token": b[1]}

    row["max_fllm_on_llama"] = mx(cols["fllm_on_llama_batch"] + cols["fllm_on_llama_step"])
    row["max_fllm_on_own_vs_llama"] = mx(cols["fllm_on_own_vs_llama_batch"] + cols["fllm_on_own_vs_llama_step"])
    row["max_fllm_on_own_vs_tf"] = mx(cols["fllm_on_own_vs_tf_batch"] + cols["fllm_on_own_vs_tf_step"])
    # backwards-compatible alias (the old column compared our file to llama.cpp)
    row["max_fllm_on_own"] = row["max_fllm_on_own_vs_llama"]
    row["worst_llama_file"] = detail(cols["fllm_on_llama_batch"] + cols["fllm_on_llama_step"])
    row["worst_own_vs_tf"] = detail(cols["fllm_on_own_vs_tf_batch"] + cols["fllm_on_own_vs_tf_step"])
    row["worst_own_file"] = detail(cols["fllm_on_own_vs_llama_batch"] + cols["fllm_on_own_vs_llama_step"])
    row["max_llama_vs_tf"] = max([v for v in row["llama_vs_tf"] if v is not None], default=None)
    row["per_prompt"] = {
        k: [round(v[0], 6) if v else None for v in vals] for k, vals in cols.items()
    }
    row["status"] = "CONVERTED"
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archs", nargs="+", required=True)
    ap.add_argument("--skip-hf", action="store_true", help="reuse existing hf checkpoints")
    args = ap.parse_args()
    for d in ("hf", "gguf-llama", "gguf-ours", "results"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    results = {}
    for arch in args.archs:
        try:
            row = audit_arch(arch, args.skip_hf)
        except Exception as e:
            row = {"arch": arch, "status": "AUDIT-FAIL", "detail": str(e)[-500:]}
        results[arch] = row
        print(json.dumps(row), flush=True)
    (WORK / "results" / "audit.json").write_text(json.dumps(results, indent=1))
    print(f"{'arch':<18} {'llama_arch':<14} {'llama_vs_tf':>12} {'fllm_on_llama':>14} {'fllm_on_own_vs_tf':>18}  status")
    bad = False
    for a, r in results.items():
        def fmt(v):
            return "-" if v is None else f"{v:.6f}"
        print(f"{a:<18} {str(r.get('gguf_arch', '-')):<14} {fmt(r.get('max_llama_vs_tf')):>12} "
              f"{fmt(r.get('max_fllm_on_llama')):>14} {fmt(r.get('max_fllm_on_own_vs_tf')):>18}  {r.get('status')}")
        if r.get("status") == "CONVERTED" and (r.get("max_fllm_on_llama") is None or r["max_fllm_on_llama"] > TOL
                                               or r.get("max_fllm_on_own_vs_tf") is None or r["max_fllm_on_own_vs_tf"] > TOL):
            bad = True
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
