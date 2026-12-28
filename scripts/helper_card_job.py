# Colab job: the expert helper on ONE real card (two pools, cuda:0 + cuda:0).
# Works in /content/job, logs to job.log, packs out.tgz, last line ALLDONE.
# Arms: A = 25% primary + 25% helper on the same card (--moe-expert-helper cuda:0:N),
# B = 25% primary alone (same primary count), C = everything resident (auto budget).
# A/B alternate over 5 rounds, C runs in rounds one, three and five. Same texts, log-probs
# compared, helper counters read after each arm. One failed arm never ends the job.
import json, os, shutil, subprocess, tarfile, time, traceback, urllib.request
# HELPER_DRY=<bin>,<model.gguf>,<folder>: the same arms on the processor with a local model, without build and download (proves the script before a card is taken)
DRY = os.environ.get("HELPER_DRY", "").split(",") if os.environ.get("HELPER_DRY") else None
JOB = DRY[2] if DRY else "/content/job"; OUT = f"{JOB}/out"; SRC = f"{JOB}/src"; BIN = DRY[0] if DRY else f"{SRC}/target/release/fllm-rs"; PORT = 18099
DEV = "cpu" if DRY else "cuda:0"; HELP = "cpu:0" if DRY else "cuda:0"
os.makedirs(OUT, exist_ok=True)
LOG = open(f"{JOB}/job.log", "w", buffering=1)
def log(*a): print(time.strftime("%H:%M:%S"), *a, file=LOG)
def sh(cmd, name, timeout=5400, env=None):
    t = time.time()
    with open(f"{OUT}/{name}.log", "w") as f:
        try: rc = subprocess.run(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout, env={**os.environ, **(env or {})}).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    log(name, "rc", rc, f"{time.time()-t:.0f}s"); return rc
def tail(name, pat=None, n=12):
    t = open(f"{OUT}/{name}.log", errors="replace").read().splitlines()
    if pat: t = [l for l in t if any(p in l for p in pat)]
    for l in t[-n:]: log("  |", l[:400])
def smi(): return subprocess.run("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
CODE = "fn area(w: f64, h: f64) -> f64 { w * h }\nfn volume(w: f64, h: f64, d: f64) -> f64 { w * h * d }\nfn surface(w: f64, h: f64, d: f64) -> f64 { 2.0 * (w * h + h * d + w * d) }\n"
PROSE = "The lighthouse keeper climbed the stairs every evening, lit the lamp, and wrote the weather into his book. In winter the waves reached the door, and he counted the ships that passed."
GERMAN = "Der Leuchtturmwaerter stieg jeden Abend die Treppe hinauf, zuendete die Lampe an und schrieb das Wetter in sein Buch. Im Winter reichten die Wellen bis an die Tuer."
PROMPT_NAMES = ["code", "prose", "german"]
PROMPTS = ["Repeat this Rust code and add a comment above each function:\n" + CODE, "Repeat this text word for word, then continue it:\n" + PROSE, "Wiederhole diesen Text Wort fuer Wort und setze ihn dann fort:\n" + GERMAN]
TOKENS = 16 if DRY else 128
def server(model, name, args, env=None):
    f = open(f"{OUT}/server-{name}.log", "w")
    p = subprocess.Popen([BIN, "serve", "--model", model, "--host", "127.0.0.1", "--port", str(PORT), "--ctx", "1024" if DRY else "2048"] + args, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env={**os.environ, **(env or {})})
    for _ in range(400):
        if p.poll() is not None: raise RuntimeError(f"server {name} ended: " + open(f"{OUT}/server-{name}.log").read()[-1500:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5).read(); return p
        except OSError: time.sleep(2)
    p.kill(); raise RuntimeError(f"server {name} not ready")
def stop(p):
    p.terminate()
    try: p.wait(30)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
def ask(prompt, n):
    mid = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=30))["data"][0]["id"]
    b = {"model": mid, "prompt": f"<|endoftext|><|user|>\n{prompt}\n<|assistant|>\n", "temperature": 0, "max_tokens": n, "logprobs": 1, "ignore_eos": True}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))
    c = r["choices"][0]; lp = c.get("logprobs") or {}
    tokens = lp.get("tokens") or []
    return {"s": time.time() - t, "n": r["usage"]["completion_tokens"], "text": c["text"],
            "tokens": tokens, "lps": lp.get("token_logprobs") or [],
            "no_logprobs": not tokens}
def metric(name):
    for l in urllib.request.urlopen(f"http://127.0.0.1:{PORT}/metrics", timeout=30).read().decode().splitlines():
        if l.startswith(name + " "): return float(l.rsplit(" ", 1)[1])
    return None
def compare(a, b):
    if a["tokens"] and b["tokens"]:
        d = 0.0
        for i, (t, u, p, q) in enumerate(zip(a["tokens"], b["tokens"], a["lps"], b["lps"])):
            if t != u: return f"token {i} ({t!r} vs {u!r}, largest log-prob difference before {d:.4f})"
            if p is not None and q is not None: d = max(d, abs(p - q))
        return None
    if a["text"] == b["text"]: return None
    n = min(len(a["text"]), len(b["text"]))
    at = next((i for i in range(n) if a["text"][i] != b["text"][i]), n)
    return f"text character {at} ({a['text'][max(0,at-20):at+20]!r} vs {b['text'][max(0,at-20):at+20]!r})"
def far(a, b):
    d = [abs(p - q) for p, q in zip(a["lps"], b["lps"]) if p is not None and q is not None]
    return f"IDENTICAL, largest log-prob difference {max(d):.5f} over {len(d)} tokens" if d else "IDENTICAL (texts)"
def maxdiff(a, b):
    d = [abs(p - q) for p, q in zip(a["lps"], b["lps"]) if p is not None and q is not None]
    return max(d) if d else 0.0
RESULT = {}; BAD = []
def download(name, fname):
    path = f"{JOB}/{fname}"
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000_000: return path
    url = f"https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct-GGUF/resolve/main/{fname}"
    if sh(f"curl -sSfL --retry 5 -o {path} {url}", name, 3600): tail(name); raise RuntimeError(f"download {fname} failed")
    return path

def arm_runs(model, label, args, env, rounds):
    """One arm's rounds. Returns {round: [runs]}; failures are logged and skipped."""
    out = {}
    for r in rounds:
        try:
            p = server(model, f"{label}-{r}", args, env)
        except Exception as e:
            log(f"ARM FAIL {label} round {r}: server start: {e!r}"); BAD.append(f"{label} round {r} start failed"); continue
        try:
            ask("Hello", 8)
            runs = []
            for i, q in enumerate(PROMPTS):
                try: x = ask(q, TOKENS)
                except Exception as e:
                    log(f"ARM FAIL {label} round {r} prompt {i} ({PROMPT_NAMES[i]}): {e!r}"); BAD.append(f"{label} r{r} p{i} failed"); x = {"s": 0.0, "n": 0, "text": "", "tokens": [], "lps": [], "no_logprobs": True, "failed": True}
                if x.get("failed"): BAD.append(f"{label} r{r} p{i} failed")
                elif x["no_logprobs"]: log(f"NO LOGPROBS {label} r{r} prompt {i} ({PROMPT_NAMES[i]}): text compared instead")
                runs.append(x)
            out[r] = runs
            for m in ("fllm_moe_expert_helper_enabled", "fllm_moe_expert_helper_slots", "fllm_moe_expert_helper_primary_slots", "fllm_moe_expert_helper_batches_total", "fllm_moe_expert_helper_rows_helper_total", "fllm_moe_expert_helper_rows_cpu_total", "fllm_moe_expert_helper_bytes_sent_total", "fllm_moe_expert_helper_bytes_returned_total", "fllm_moe_expert_helper_failures_total", "fllm_moe_expert_helper_fallbacks_total", "fllm_moe_expert_helper_switch_offs_total"):
                log(f"counter {label} r{r} {m} {metric(m)}")
            if label == "helper" and (not (metric("fllm_moe_expert_helper_rows_helper_total") or 0) > 0 or metric("fllm_moe_expert_helper_switch_offs_total")):
                log(f"ARM FAIL helper round {r}: the helper computed no rows or was switched off"); BAD.append(f"helper r{r} not used to the end")
            tail(f"server-{label}-{r}", ["expert helper", "hot-expert", "would not fit"], 6)
        except Exception as e:
            log(f"ARM FAIL {label} round {r}: {e!r}"); BAD.append(f"{label} round {r} failed")
        finally:
            stop(p); time.sleep(2)
    return out

def real_model():
    model = DRY[1] if DRY else download("download-q4_k_m", "olmoe-1b-7b-0924-instruct-q4_k_m.gguf")
    log("model q4_k_m", f"{os.path.getsize(model)/1e9:.2f} GB")
    base = {"FLLM_OUTPUT_CACHE": "off", "FLLM_PREFIX_CACHE": "off", "FLLM_MOE_EXPERT_HELPER": "off"}
    # Slot sizes from the plan: total experts and average expert bytes on this card.
    sh(f"{BIN} plan {model} --ctx 2048 --device {DEV} --json > {OUT}/plan.json 2> {OUT}/plan.err", "plan", 600)
    try: plan = json.load(open(f"{OUT}/plan.json"))
    except ValueError: log("PLAN FAIL", open(f"{OUT}/plan.err").read()[:600]); BAD.append("plan failed"); plan = {}
    if isinstance(plan, list): plan = plan[0]
    log("plan keys", sorted(plan)[:60])
    total = plan.get("expert_total")
    avg = plan.get("expert_avg_bytes")
    if not total or not avg:
        # OLMoE: 16 layers of 64 experts; the file without its dense part, spread over them
        BAD.append("plan gave no expert figures"); log("plan without expert figures", str(plan)[:900]); total = 1024; avg = os.path.getsize(model) * 95 // 100 // total
    quarter = max(1, total // 4)
    mib = (quarter * avg + (1 << 20) - 1) >> 20
    log(f"plan: total experts {total}, avg expert {avg} bytes; quarter = {quarter} slots = {mib} MiB")
    args_helper = ["--device", DEV, "--gpu-expert-cache", f"{mib}M", "--moe-expert-helper", f"{HELP}:{quarter}"]
    args_primary = ["--device", DEV, "--gpu-expert-cache", f"{mib}M"]
    args_all = ["--device", DEV]
    env = {**base, "FLLM_MOE_EXPERT_HELPER": "off"}
    # A/B alternate over 5 rounds (order flipped each round against drift); C in rounds one, three and five.
    speed = {"helper": [], "primary": [], "all": []}; keep = {}
    for r in range(1 if DRY else 5):
        order = [("helper", args_helper), ("primary", args_primary)] if r % 2 == 0 else [("primary", args_primary), ("helper", args_helper)]
        for label, args in order:
            # the helper arm keeps the helper whatever the measured gate says, otherwise the comparison ends after a few batches
            runs = arm_runs(model, label, args, {**env, "FLLM_MOE_EXPERT_HELPER_GATE": "off"} if label == "helper" else env, [r])
            if r in runs:
                keep.setdefault(label, runs[r])
                speed[label].append([x["n"] / x["s"] if x["s"] > 0 else 0.0 for x in runs[r]])
        if r in (0, 2, 4):
            runs = arm_runs(model, "all", args_all, env, [r])
            if r in runs:
                keep.setdefault("all", runs[r])
                speed["all"].append([x["n"] / x["s"] if x["s"] > 0 else 0.0 for x in runs[r]])
    # and three rounds as a user gets it: the gate decides
    runs = arm_runs(model, "gated", args_helper, env, [0, 1, 2])
    for r in (0, 1, 2):
        if r in runs:
            keep.setdefault("gated", runs[r])
            speed.setdefault("gated", []).append([x["n"] / x["s"] if x["s"] > 0 else 0.0 for x in runs[r]])
    for label in ("helper", "primary", "all"):
        if label not in keep: BAD.append(f"{label} never produced a run"); continue
        for i, x in enumerate(keep[label]):
            if x.get("failed"): BAD.append(f"{label} prompt {i} failed")
    def med(label, i):
        v = sorted(s[i] for s in speed.get(label, []) if len(s) > i)
        return v[len(v) // 2] if v else None
    if "helper" in keep and "primary" in keep:
        # Against the processor arm a parting is reported with both log-probs
        # (summation-order near-ties are expected there) and fails the run
        # only when the log-prob gap before the parting is large.
        for i, (a, b) in enumerate(zip(keep["primary"], keep["helper"])):
            at = compare(a, b)
            if at is None:
                log(f"helper against primary-25, prompt {i} ({PROMPT_NAMES[i]}): {far(a, b)}")
            else:
                log(f"helper against primary-25, prompt {i} ({PROMPT_NAMES[i]}): parts at {at}")
                k = int(at.split()[1])
                pa = a["lps"][k] if k < len(a["lps"]) else None
                pb = b["lps"][k] if k < len(b["lps"]) else None
                if pa is not None and pb is not None and abs(pa - pb) > 0.25:
                    BAD.append(f"helper prompt {i} parts from primary-25 with log-prob gap {abs(pa - pb):.4f} at token {k} ({pa:.4f} vs {pb:.4f})")
    if "helper" in keep and "all" in keep:
        # PASS is judged against the all-on-card arm: the same text, token for token.
        for i, (a, b) in enumerate(zip(keep["all"], keep["helper"])):
            at = compare(a, b)
            log(f"helper against all-resident, prompt {i} ({PROMPT_NAMES[i]}): {far(a, b) if at is None else 'parts at ' + at}")
            if at is not None: BAD.append(f"helper prompt {i} parts from all-resident at {at}")
    for i in range(3):
        g, h, pr = med("gated", i), med("helper", i), med("primary", i)
        if g is not None and (h is not None or pr is not None):
            best = max(x for x in (h, pr) if x is not None)
            if best > 0 and g < 0.9 * best:
                BAD.append(f"gated prompt {i} more than 10% slower than the better of helper/primary ({g:.1f} vs {best:.1f} tok/s)")
    for label in ("helper", "gated", "primary", "all"):
        if not speed.get(label): continue
        for i in range(3):
            v = sorted(s[i] for s in speed[label] if len(s) > i)
            if v: log(f"{label} prompt {i} ({PROMPT_NAMES[i]}): {v[len(v)//2]:.1f} tok/s median (n={len(v)}, {v[0]:.1f}..{v[-1]:.1f})")
    json.dump({k: v for k, v in keep.items()}, open(f"{OUT}/runs.json", "w"))
    return "PASS" if not BAD else "FAIL " + "; ".join(BAD[:12])

try:
    log(smi(), "| cores", os.cpu_count(), "|", subprocess.run("free -g | sed -n 2p; df -h /content | tail -1", shell=True, capture_output=True, text=True).stdout.replace("\n", " | "))
    if not DRY:
        for _ in range(120):
            if os.path.exists(f"{JOB}/src.ok"): break
            time.sleep(5)
        want, got = open(f"{JOB}/src.ok").read().split()[0], subprocess.run(["sha256sum", f"{JOB}/src.tgz"], capture_output=True, text=True).stdout.split()[0]
        assert want == got, "source archive damaged"
        tarfile.open(f"{JOB}/src.tgz").extractall(JOB)
        rc = sh(f"""set -e
curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal; . $HOME/.cargo/env; cd {SRC}
[ -d third_party/cutlass/include ] || git clone -q --depth 1 -b v4.8.0 https://github.com/NVIDIA/cutlass third_party/cutlass || true
[ -d third_party/flashinfer/include ] || git clone -q --depth 1 -b v0.6.5 https://github.com/flashinfer-ai/flashinfer third_party/flashinfer || true
FLLM_CUDA_ARCHS=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .) cargo build --release --locked -p fllm-engine --features rust-gpu,cuda --bin fllm-rs""", "build")
        if rc: tail("build", n=30); raise RuntimeError("build failed")
        rc = sh(f"{BIN} selftest-gpu --device cuda --only moe", "selftest-moe", 1200); tail("selftest-moe", ["checks", "FAIL"], 20); RESULT["moe-selftest"] = "PASS" if rc == 0 else "FAIL"
    try: RESULT["helper"] = real_model()
    except Exception: RESULT["helper"] = "FAIL (continued)"; log("ERROR real_model", traceback.format_exc()[-1200:])
except Exception: log("ERROR", traceback.format_exc()[-1500:])
finally:
    log("RESULT", json.dumps(RESULT)); shutil.copy(f"{JOB}/job.log", f"{OUT}/job.log")
    with tarfile.open(f"{JOB}/out.tgz", "w:gz") as t: t.add(OUT, "out")
    log("ALLDONE")
