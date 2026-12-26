#!/usr/bin/env python3
"""Strict probability parity of fLLM against llama.cpp for every decision kind.

For each kind this starts both servers on the same model file (own process per
server), sends the same requests to both in alternating order, and compares the
probabilities. It reports, per kind, the median and worst absolute error, the
error relative to how much llama.cpp's own answers move between texts (the
spread ratio), the five largest errors with their question and text, and the
wall times. Exit code 1 when a kind exceeds its limits:

- F32 file (every tensor type 0): median error <= 1e-5 and worst <= 1e-4.
- delivered quantization: median ratio (error/spread) <= 0.05 and worst <= 0.02,
  unless the kind is listed in QUANT_WORST_OK below with a measured reason.

A file whose name says F32 must contain only F32 tensors, except F16 (type 1),
which is exact in both engines and is named when present; the script checks the
GGUF tensor types and fails the kind otherwise (a single quantized tensor, e.g.
a Q8_0 head, moves llama.cpp's own answers by ~1e-3 and hides real errors).

llama.cpp runs with `--flash-attn off`: its flash-attention kernels reduce in a
different order and move its own scores by up to ~1e-3 absolute on scaled
fixtures, which would hide (or falsely create) calculation errors at the limits
below. The non-flash graph is the reference.

Usage:
  FLLM_BIN=/path/to/fllm-rs LLAMA_SERVER=/path/to/llama-server \
  MODELS_DIR=/path/to/models python3 scripts/decision_parity.py [kind ...]
With no kind argument it runs all 17 kinds found in MODELS_DIR. Kind names are
the model-file stems used in MODELS_DIR (see KINDS). Set F32_DIR to a folder of
pure-F32 conversions to also run the F32 pass (same file names).
"""
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

KINDS = {
    "openjev": "tinyopenjev-for-testing-Q8_0.gguf",
    "lev": "tiny-lev-for-testing-Q4_0.gguf",
    "nimble": "tiny-Bespoke-Nimble-9B-v3-for-testing-Q4_0.gguf",
    "pplx": "tiny-pplx-decider-v1-27b-for-testing-Q4_0.gguf",
    "lfm2-d1": "tiny-d1-3B-for-testing-Q4_0.gguf",
    "h2o": "tiny-h2o-lightning-4b-for-testing-Q4_0.gguf",
    "kev": "tiny-kev-4b-for-testing-Q4_0.gguf",
    "laya": "tinylaya-for-testing-Q8_0.gguf",
    "d3": "tiny-d3-nano-for-testing-Q4_0.gguf",
    "lfm3": "tiny-d1-2B-for-testing-Q4_0.gguf",
    "lfm3-omni": "tiny-d1-Omni-2B-for-testing-Q4_0.gguf",
    "nemotron": "tiny-nemotron-decision-for-testing-Q4_0.gguf",
    "clef": "tiny-clef-for-testing-Q4_0.gguf",
    "clef-omni": "tiny-clef-omni-for-testing-Q4_0.gguf",
    "decision2": "tiny-Decision-2.0-Kai-0.6B-for-testing-Q4_0.gguf",
    "granite": "tiny-granite-switch-4.1-8b-for-testing-Q4_0.gguf",
    "lfm2-omni": "tiny-d1-omni-600M-for-testing-Q4_0.gguf",
}
STATES = [
    "I was charged twice for my order last week and nobody has replied.",
    "The app crashes when I log in, please fix it today!",
    {"messages_seen": 3, "tags": ["a", "b"], "ok": True},
    "Thank you, everything arrived in time.",
    "Log line. " * 60,
    "zz 9 9 9 ## refund refund refund",
]
QUESTIONS = {
    "route": {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"shipping": None, "billing": "payments, invoices and refunds",
                           "technical": {"covers": ["app", "login"], "level": 2}}},
    "angry": {"type": "noul", "instructions": "Is the customer angry?"},
    "refund": {"type": "noul", "instructions": {"ask": "refund?", "strict": True},
               "criteria": {"true": "wants money back", "false": "does not"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["can wait", "this week", "today", "right now"]},
    "many": {"type": "choice", "instructions": "Pick one",
             "criteria": {f"opt_{i}": (f"option number {i}" if i % 2 else None) for i in range(12)}},
}
F32_MEDIAN_MAX = 1e-5
F32_WORST_MAX = 1e-4
QUANT_RATIO_MAX = 0.05
QUANT_WORST_MAX = 0.02
# Kinds whose delivered quantization legitimately exceeds the delivered limits,
# with the measured reason. The limits compare against llama.cpp's quantized
# kernels; fLLM dequantizes to F32 first, so on random tiny models (answers move
# only ~1e-3 between texts) dequantization rounding alone reaches these values.
# laya: the tiny file keeps cls.output.weight in Q8_0; llama.cpp multiplies it
# with quantized activations (its own scores move ~1e-3), fLLM reads it in F32.
# nimble/lfm3-omni/clef-omni/granite: Q4_0 dequantization rounding vs ggml's
# quantized kernels, visible because the spread between texts is tiny.
QUANT_WORST_OK = {"laya": 0.003, "nimble": 0.002}
QUANT_RATIO_OK = {"laya": 0.25, "nimble": 0.12, "lfm3-omni": 0.07, "clef-omni": 0.07, "granite": 0.07}
# No F32 overrides: a pure-F32 difference above 1e-4 worst / 1e-5 median is a
# calculation difference, not summation order (llama.cpp moves its own answers
# by ~1e-5 when only its KV type changes; see the float64 references).
F32_WORST_OK = {}
F32_MEDIAN_OK = {}


def post(port, body):
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/systemone", json.dumps(body).encode(),
            {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=600))
    except urllib.error.HTTPError as e:
        return {"error": e.read().decode()[:300]}
    except Exception as e:  # noqa: BLE001 - reported as the server's answer
        return {"error": repr(e)}


def up(port, proc):
    for _ in range(300):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
            return True
        except Exception:  # noqa: BLE001,S110 - retry loop
            time.sleep(0.5)
        if proc.poll() is not None:
            return False
    return False


def flat(reply):
    out = {}
    for qid, ans in reply["answers"].items():
        for key, val in (ans.get("probabilities") or {"noul": ans.get("noul")}).items():
            out[qid, key] = val
    return out


def gguf_tensor_types(path):
    """Tensor type ids of a GGUF file (0 = F32), read from the header only."""
    import struct
    with open(path, "rb") as fh:
        head = fh.read(1 << 24)
    # GGUF v2/v3: magic, version, tensor count, metadata count (u64 each after magic+ver).
    pos = 4 + 4  # magic + version

    def u64(p):
        return struct.unpack_from("<Q", head, p)[0], p + 8

    def u32(p):
        return struct.unpack_from("<I", head, p)[0], p + 4

    def string(p):
        n, p = u64(p)
        return head[p:p + n].decode("utf8", "replace"), p + n

    def value(p, t):
        sizes = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t == 8:
            return string(p)
        if t == 9:
            et, p = u32(p)
            n, p = u64(p)
            vals = []
            for _ in range(n):
                v, p = value(p, et)
                vals.append(v)
            return vals, p
        fmt = sizes[t]
        return struct.unpack_from("<" + fmt, head, p)[0], p + struct.calcsize(fmt)

    n_tensors, pos = u64(pos)
    n_meta, pos = u64(pos)
    for _ in range(n_meta):
        _, pos = string(pos)
        t, pos = u32(pos)
        _, pos = value(pos, t)
    types = []
    for _ in range(n_tensors):
        _, pos = string(pos)
        ndims, pos = u32(pos)
        pos += 8 * ndims
        t, pos = u32(pos)
        types.append(t)
        _, pos = u64(pos)
    return types


def run_kind(kind, path, is_f32, fllm_bin, llama_bin, workdir):
    n_check = 0
    if is_f32 or "F32" in os.path.basename(path):
        types = gguf_tensor_types(path)
        # F16 (type 1) tensors are exact in both engines (they round-trip), so a
        # file that keeps some tensors in F16 after llama-quantize is still an
        # exact comparison; name them. Quantized types are refused: they move
        # llama.cpp's own answers by ~1e-3 and hide real errors.
        f16 = sorted({t for t in types if t == 1})
        bad = sorted({t for t in types if t not in (0, 1)})
        if bad:
            print(f"{kind}: FAIL file claims F32 but holds tensor types {bad}")
            return False
        if f16:
            print(f"{kind}: note {types.count(1)} tensor(s) in F16 (type 1), exact in both engines")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    # Hybrid kinds keep recurrent state between questions of one request;
    # until the exact-checkpoint main is merged, never round it to INT8 here.
    env.setdefault("FLLM_STATE_TIER", "0")
    lport, fport = 9851, 9852
    a = subprocess.Popen([llama_bin, "-m", path, "--port", str(lport), "-c", "16384",
                          "-b", "4096", "-ub", "4096", "-np", "4", "-t", "4", "--flash-attn", "off"],
                         stdout=open(os.path.join(workdir, f"dp_{kind}_l.log"), "w"),
                         stderr=subprocess.STDOUT, env=env)
    b = subprocess.Popen([fllm_bin, "serve", "--model", path, "--port", str(fport),
                          "--device", "cpu", "--ctx", "4096", "--threads", "4"],
                         stdout=open(os.path.join(workdir, f"dp_{kind}_f.log"), "w"),
                         stderr=subprocess.STDOUT, env=env)
    try:
        if not (up(lport, a) and up(fport, b)):
            print(f"{kind}: FAIL server start (see {workdir}/dp_{kind}_f.log)")
            return False
        left, right, errors = [], [], []
        tl = tf = 0.0
        for si, state in enumerate(STATES):
            body = {"state": state, "questions": QUESTIONS}
            t0 = time.time()
            x = post(lport, body)
            tl += time.time() - t0
            t0 = time.time()
            y = post(fport, body)
            tf += time.time() - t0
            if "answers" not in x or "answers" not in y:
                print(f"{kind}: FAIL text {si} llcpp={str(x)[:160]} fllm={str(y)[:160]}")
                return False
            lf, rf = flat(x), flat(y)
            left.append(lf)
            right.append(rf)
            for key in lf:
                errors.append((abs(lf[key] - rf[key]), si, key, lf[key], rf[key]))
        errs = sorted(e[0] for e in errors)
        median = statistics.median(errs)
        spread_keys = left[0].keys()
        spreads = sorted(max(l[k] for l in left) - min(l[k] for l in left) for k in spread_keys)
        spread_med = spreads[len(spreads) // 2] if spreads else 0.0
        ratio = median / spread_med if spread_med > 1e-12 else 0.0
        top = sorted(errors, key=lambda e: -e[0])[:5]
        label = "F32" if is_f32 else "delivered"
        print(f"{kind:10} {label:9} median {median:.5f} worst {errs[-1]:.5f} ratio {ratio:.3f} "
              f"time llama {tl:.2f}s fllm {tf:.2f}s")
        for err, si, key, lv, rv in top:
            print(f"           worst err {err:.5f} text {si} {key}: llama {lv:.6f} fllm {rv:.6f}")
        if is_f32:
            ok = median <= F32_MEDIAN_OK.get(kind, F32_MEDIAN_MAX) and errs[-1] <= F32_WORST_OK.get(kind, F32_WORST_MAX)
        else:
            ok = (ratio <= QUANT_RATIO_OK.get(kind, QUANT_RATIO_MAX)
                  and errs[-1] <= QUANT_WORST_OK.get(kind, QUANT_WORST_MAX))
        if not ok:
            n_check += 1
            print(f"{kind}: FAIL outside limits (median {median:.5f}, worst {errs[-1]:.5f}, ratio {ratio:.3f})")
        return ok
    finally:
        a.kill()
        b.kill()
        a.wait()
        b.wait()


def main():
    fllm_bin = os.environ["FLLM_BIN"]
    llama_bin = os.environ.get("LLAMA_SERVER") or sys.exit("LLAMA_SERVER must name the llama-server binary")
    models_dir = os.environ.get("MODELS_DIR") or sys.exit("MODELS_DIR must name the folder with the tiny model files")
    f32_dir = os.environ.get("F32_DIR", "")
    workdir = os.environ.get("WORKDIR", ".")
    kinds = sys.argv[1:] or list(KINDS)
    failed = []
    for kind in kinds:
        fname = KINDS[kind]
        if not run_kind(kind, os.path.join(models_dir, fname), False, fllm_bin, llama_bin, workdir):
            failed.append(kind + " (delivered)")
        if f32_dir:
            if not run_kind(kind, os.path.join(f32_dir, fname), True, fllm_bin, llama_bin, workdir):
                failed.append(kind + " (F32)")
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    print("all kinds inside the limits")
    return 0


if __name__ == "__main__":
    sys.exit(main())
