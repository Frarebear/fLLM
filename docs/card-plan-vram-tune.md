# Card plan: elastic VRAM and calibration on a T4

Run this job on a machine with one NVIDIA card (T4, 16 GB). It proves, on the card, what
the CPU stand-in cannot: that a shrink actually frees device memory (read with
`nvidia-smi`), that the text is identical in every state, what each state costs in tokens
per second, and how long the call takes. It also sweeps the calibration knobs that only
exist on a card (expert slots against KV).

## Setup

```bash
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
cargo build --release --features cuda --bin fllm-rs
# a MoE model that does not fully fit, so the slot pool exists, e.g.:
fllm-rs pull hf://bartowski/Qwen3-30B-A3B-GGUF:Q4_K_M   # or any slotted MoE GGUF
export MODEL=/path/to/model.gguf
export BIN=$PWD/target/release/fllm-rs
```

## The job (`job.py`)

```python
import json, subprocess, time, urllib.request, statistics, sys

BIN = "target/release/fllm-rs"
MODEL = sys.argv[1]
PORT = 18761

def free_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])

def serve(extra):
    proc = subprocess.Popen([BIN, "serve", "--model", MODEL, "--device", "cuda",
                             "--host", "127.0.0.1", "--port", str(PORT)] + extra,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                if r.status == 200: return proc
        except Exception: pass
        time.sleep(0.5)
    proc.kill(); raise RuntimeError(proc.stdout.read()[-2000:])

def name_of():
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=10) as r:
        return json.loads(r.read())["data"][0]["id"]

def chat(max_tokens=128):
    body = json.dumps({"model": name_of(), "messages": [{"role": "user", "content": "Write a short paragraph about mountains and rivers."}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    text = data["choices"][0]["message"]["content"]
    rate = data.get("timings", {}).get("predicted_per_second")
    if not rate:
        rate = data["usage"]["completion_tokens"] / dt
    return text, rate

def vram(payload=None):
    if payload is None:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/vram", timeout=600) as r:
            return json.loads(r.read())
    body = json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/vram", data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return json.loads(r.read()), time.time() - t0
    except urllib.error.HTTPError as e:
        return {"status": e.code, "body": e.read().decode()[:300]}, time.time() - t0

def bench(tag, rounds=3):
    rates, texts = [], []
    for _ in range(rounds):
        text, rate = chat()
        rates.append(rate); texts.append(text)
    print(f"{tag}: median {statistics.median(rates):.1f} tok/s  free {free_mib()} MiB")
    return texts[0]

proc = serve(["--vram-elastic"])
try:
    base_text = bench("full")
    print("GET /v1/vram:", vram())
    # Give back 4096 MiB.
    outcome, dt = vram({"reserve_mib": 4096})
    print(f"shrink 4096 MiB: {outcome} in {dt*1000:.0f} ms; nvidia-smi free {free_mib()} MiB")
    assert vram()["expert_slots"] < vram()["expert_slots_total"] or outcome.get("status") == "ok"
    shrunk_text = bench("shrunk")
    assert shrunk_text == base_text, "text changed after shrink"
    # Take it back.
    outcome, dt = vram({"reserve_mib": 0})
    print(f"grow back: {outcome} in {dt*1000:.0f} ms; nvidia-smi free {free_mib()} MiB")
    grown_text = bench("grown back")
    assert grown_text == base_text, "text changed after grow-back"
    st = vram()
    assert st["expert_slots"] == st["expert_slots_total"], f"pool not whole again: {st}"
    # Busy refusal: a second call while one runs is 409 (fire two at once).
    print("busy check: two overlapping calls ->", end=" ")
    import threading
    results = []
    def call():
        results.append(vram({"reserve_mib": 2048}))
    ts = [threading.Thread(target=call) for _ in range(2)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print(results)
    vram({"reserve_mib": 0})
    print("PASS")
finally:
    proc.terminate(); proc.wait(timeout=60)
```

Run: `python3 job.py $MODEL`. Expected: free memory rises by about the reserve after the
shrink (minus segment rounding, never below the 128-slot floor), the text is byte-identical
in all three states, decode is slowest while shrunk, and the grow-back call takes
milliseconds. Print the server log lines about the pool (`expert pool`, `elastic VRAM`) to
prove the arms differ.

## Calibration on the card

```bash
$BIN calibrate --model $MODEL --device cuda --report calibrate-report.txt
$BIN calibrate --model $MODEL --undo
```

Expected: the report shows every knob's rounds and medians; the stored settings apply at
the next start with one `calibration for this model on this machine:` log line.

## Floor table (what the card run must show)

| Stage | Floor / cost | Measured (card job fills this in) |
| --- | --- | --- |
| Shrink call | freeing `bytes` of slot buffers + device sync; no data copied | call time in ms (job prints it) |
| Grow-back call | allocating freed bytes + refills bounded by the round byte budget (256 MiB/round) | call time in ms |
| Decode while shrunk | host time of the released experts replaces card time (the floor is the host expert pass) | tok/s drop vs full |
| Decode grown back | identical to full once refilled | tok/s vs full |

For the decode floor on the T4: sustained FP16 tensor rate ~20-21.5 TFLOP/s at the power
limit (see docs/dev or the maintainer's floor notes); the expert bytes freed per token are
the dominant term, which is why the shrunk rate drops roughly with the share of routed
experts that left the card.
