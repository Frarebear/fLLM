#!/usr/bin/env python3
"""Side-by-side cache-key probe: same prompt plain, then with each field; cache_salt = fresh truth.
Usage: binary port"""
import json, subprocess, sys, time, urllib.request, urllib.error
FB, PORT = sys.argv[1], int(sys.argv[2])
BASE = f"http://127.0.0.1:{PORT}"
REAL = "/opt/data/cache/scratch/wave/work-cache-key/qwen05"
def req(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(BASE + path, data=data, method=method, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=300) as resp:
            out = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        return None, time.time() - t0, f"HTTP {e.code} {e.read().decode()[:120]}"
    return out, time.time() - t0, ""
proc = subprocess.Popen([FB, "serve", "--model", REAL, "--device", "cpu", "--port", str(PORT), "--host", "127.0.0.1", "--threads", "8", "--ctx", "1024"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    deadline = time.time() + 300; ok = False; mid = None
    while time.time() < deadline:
        if proc.poll() is not None: break
        try:
            m, _, _ = req("GET", "/v1/models")
            if m: mid = m["data"][0]["id"]; ok = True; break
        except Exception:
            pass
        time.sleep(3)
    if not ok:
        print("SERVER-FAIL", flush=True); sys.exit(2)
    print("model", mid, flush=True)
    PROMPT = "The capital of France is"
    FIELDS = [
        ("plain", {}),
        ("min_tokens=20", {"min_tokens": 20}),
        ("stop_token_ids=[13]", {"stop_token_ids": [13]}),
        ("ignore_eos", {"ignore_eos": True}),
        ("dry_multiplier=2", {"dry_multiplier": 2.0}),
        ("logit_bias 13:-100", {"logit_bias": {"13": -100}}),
        ("logit_bias 13:+100", {"logit_bias": {"13": 100}}),
        ("presence_penalty=1.5", {"presence_penalty": 1.5}),
        ("frequency_penalty=1.5", {"frequency_penalty": 1.5}),
        ("repetition_penalty=1.5", {"repetition_penalty": 1.5}),
        ("stop=[. Paris]", {"stop": [". Par"]}),
        ("seed=42", {"seed": 42}),
    ]
    def call(extra, salt=None):
        body = {"model": mid, "prompt": PROMPT, "max_tokens": 24, "temperature": 0}
        body.update(extra)
        if salt: body["cache_salt"] = salt
        r, dt, err = req("POST", "/v1/completions", body)
        if r is None: return None, dt, err
        ch = r["choices"][0]
        return (ch["text"], ch.get("finish_reason"), r.get("usage", {}).get("completion_tokens"), "fllm_cache" in r), dt, ""
    base, bdt, _ = call({})
    print(f"plain: {base!r} t={bdt:.2f}s", flush=True)
    hit, hdt, _ = call({})
    print(f"plain again (expect hit): hit={hit[3] if hit else None} t={hdt:.2f}s", flush=True)
    for label, extra in FIELDS[1:]:
        fresh, fdt, ferr = call(extra, salt="fresh-" + label)
        warm, wdt, werr = call(extra)
        same = fresh is not None and warm is not None and fresh[:3] == warm[:3]
        hitflag = warm[3] if warm else None
        print(f"{label}: fresh={fresh[:3] if fresh else ferr!r} warm={warm[:3] if warm else werr!r} warm_hit={hitflag} warm_eq_fresh={same} t_fresh={fdt:.2f} t_warm={wdt:.2f}", flush=True)
finally:
    proc.terminate()
    try: proc.wait(timeout=20)
    except Exception: proc.kill()
print("PROBE DONE", flush=True)
