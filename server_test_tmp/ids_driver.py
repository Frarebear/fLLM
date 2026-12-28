#!/usr/bin/env python3
"""Token-id server checks: suffix on (pp=2) vs off (pp=2) vs off (1 stage), 4 id prompts.
Usage: driver.py MODEL.gguf LABEL BIN"""
import json, signal, subprocess, sys, time, urllib.request, urllib.error

MODEL = sys.argv[1]
LABEL = sys.argv[2]
BIN = sys.argv[3]
PORT = 18098
# repeating id patterns (suffix speculation needs repetition to draft)
PROMPTS = [
    [10, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30],
    [5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 5, 5, 5, 5, 6, 6, 6, 6],
    [100, 200, 100, 200, 100, 200, 100, 200, 100, 200],
    [42, 1, 2, 3, 42, 1, 2, 3, 42, 1, 2, 3, 42, 1, 2, 3],
]

def wait_up(proc, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server did not come up")

def complete(ids, model_id, timeout=120):
    body = json.dumps({"model": model_id, "prompt": ids, "max_tokens": 48,
                       "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        return f"<HTTP {e.code}: {e.read().decode()[:300]}>"
    except Exception as e:
        return f"<{type(e).__name__}: {e}>"
    ch = data["choices"][0]
    return repr(ch.get("text", "")) + f" tokens={ch.get('token_ids', ch.get('logprobs'))}"

def run_arm(name, extra):
    args = [BIN, "serve", "--model", MODEL, "--device", "cpu", "--port", str(PORT), "--host", "127.0.0.1"] + extra
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_up(proc)
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=10) as r:
            model_id = json.load(r)["data"][0]["id"]
        print(f"[{LABEL}] arm={name} UP model={model_id}")
        texts = [complete(p, model_id) for p in PROMPTS]
        return texts
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.communicate(timeout=30)
                print(f"[{LABEL}] arm={name} SIGTERM rc={proc.returncode}")
            except subprocess.TimeoutExpired:
                proc.kill(); proc.communicate(timeout=10)
                print(f"[{LABEL}] arm={name} SIGTERM TIMEOUT (killed)")
        else:
            print(f"[{LABEL}] arm={name} EXITED rc={proc.returncode} (no SIGTERM needed)")

pp2 = ["--pipeline-parallel-size", "2"]
suffix = ["--speculative", "suffix", "--num-speculative-tokens", "6"]
arms = {}
for name, extra in [("suffix-pp2", pp2 + suffix), ("off-pp2", pp2), ("off-pp1", [])]:
    try:
        arms[name] = run_arm(name, extra)
    except Exception as e:
        print(f"[{LABEL}] arm={name} FAILED: {e}")
        arms[name] = ["<arm failed>"]
a, b, c = arms["suffix-pp2"], arms["off-pp2"], arms["off-pp1"]
for i in range(len(PROMPTS)):
    print(f"[{LABEL}] prompt {i}: suffix-pp2==off-pp2: {a[i] == b[i]}; off-pp2==off-pp1: {b[i] == c[i]}")
    if a[i] != b[i]:
        print("  suffix-pp2:", repr(a[i][:240]))
        print("  off-pp2   :", repr(b[i][:240]))
    if b[i] != c[i]:
        print("  off-pp2   :", repr(b[i][:240]))
        print("  off-pp1   :", repr(c[i][:240]))
print(f"[{LABEL}] ALL IDENTICAL: {a == b == c}")
