#!/usr/bin/env python3
"""Kill test: a worker fails its Nth step on a running pp=2 server.
Records: warm-up answer, the failing request (non-stream status+body, then a
streamed one), /health and /ready after the failure, process exit code and
the time from failure to exit. Usage: kill_driver.py MODEL BIN STEP"""
import json, subprocess, sys, time, urllib.request, urllib.error, os

MODEL, BIN, STEP = sys.argv[1], sys.argv[2], sys.argv[3]
PORT = 18097

def call(method, path, body=None, timeout=10, keep=400):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return r.status, raw[:keep]
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()[:keep]
    except Exception as e:
        return None, f"<{type(e).__name__}: {e}>"

def wait_up(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early {proc.returncode}")
        s, _ = call("GET", "/health", timeout=2)
        if s == 200:
            return
        time.sleep(0.5)
    raise RuntimeError("server did not come up")

env = dict(os.environ, FLLM_FAIL_WORKER_STEP_AFTER=STEP)
proc = subprocess.Popen([BIN, "serve", "--model", MODEL, "--device", "cpu", "--port", str(PORT),
                         "--host", "127.0.0.1", "--pipeline-parallel-size", "2",
                         "--speculative", "suffix", "--num-speculative-tokens", "6"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
try:
    wait_up(proc)
    _, models = call("GET", "/v1/models", keep=100000)
    model_id = json.loads(models)["data"][0]["id"]
    print(f"[kill] UP model={model_id} hook_fails_worker_step={STEP}", flush=True)
    # unique prompt per request: the answer cache must not serve these without steps
    def fresh_prompt(i):
        return [10, 20, 30, 1000 + i, 2000 + i] * 4
    prompt = fresh_prompt(0)
    # warm/small request (may itself cross the failing step depending on STEP)
    s, body = call("POST", "/v1/completions", {"model": model_id, "prompt": prompt, "max_tokens": 8, "temperature": 0}, timeout=120)
    print(f"[kill] warm-up: status={s} body={body!r}", flush=True)
    # keep asking until the server dies or 40 requests went through
    t_fail = None
    for i in range(40):
        if proc.poll() is not None:
            break
        s, body = call("POST", "/v1/completions", {"model": model_id, "prompt": fresh_prompt(i + 1), "max_tokens": 32, "temperature": 0}, timeout=120)
        print(f"[kill] req {i}: status={s} body={body[:160]!r}", flush=True)
        if s not in (200,):
            t_fail = time.time()
            break
    if t_fail is None and proc.poll() is None:
        # hook did not fire within the requests; report honestly
        print("[kill] hook never fired within 40 requests", flush=True)
    else:
        if t_fail is None:
            t_fail = time.time()
        # health/ready right after the failure
        for path in ("/health", "/ready"):
            s2, b2 = call("GET", path, timeout=5)
            print(f"[kill] after failure {path}: status={s2} body={b2!r}", flush=True)
        # a streamed request against the dying/dead server
        s3, b3 = call("POST", "/v1/chat/completions",
                      {"model": model_id, "messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 8}, timeout=30)
        print(f"[kill] streamed after failure: status={s3} body={b3!r}", flush=True)
        try:
            rc = proc.wait(timeout=60)
            print(f"[kill] process exited rc={rc} after {time.time()-t_fail:.1f}s from first failure", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[kill] process STILL RUNNING 60s after failure (rc=None)", flush=True)
            proc.kill(); proc.wait(timeout=10)
            print(f"[kill] killed, rc={proc.returncode}", flush=True)
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(timeout=10)
    out = proc.stdout.read() if proc.stdout else ""
    tail = [ln for ln in out.splitlines() if "rank" in ln or "group" in ln or "panicked" in ln][-6:]
    for ln in tail:
        print("[kill] log:", ln, flush=True)
