#!/usr/bin/env python3
"""Card plan for the expert helper (`--moe-expert-helper`), as an executable script.

Runs the measurement list of docs/helper-card-plan.md against a built
`fllm-rs` binary and prints the figures that page asks for: the planned
primary/helper split, the rows and bytes the helper moved, the wall time per
token with the helper on and off, and whether the answers agree.

Usage:
    python3 scripts/helper_card_plan.py --binary ./target/release/fllm-rs \
        --model BIG-MOE.gguf --device cuda:0 --helper cuda:1 [--port 8123]

With `--dry-run` nothing is started: the exact commands are printed (the
container-runnable shape with two backends on one card is the default when no
second device is named). Every number printed names the device pair, the model
file and the raw outputs it came from.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.request


def run(cmd, timeout=120):
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return proc


def get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode()


def post(url, payload, timeout=120):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def metrics(port):
    text = get(f"http://127.0.0.1:{port}/metrics")
    out = {}
    for line in text.splitlines():
        if line.startswith("fllm_expert_helper_") and " " in line:
            key, _, val = line.partition(" ")
            try:
                out[key] = float(val)
            except ValueError:
                out[key] = val.strip()
    return out


def chat(port, prompt, max_tokens=32):
    return post(f"http://127.0.0.1:{port}/v1/chat/completions", {
        "model": "helper-card-plan",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    })


def serve_once(binary, model, device, helper, port, prompt):
    """Start one server, ask one greedy question, return (answer, seconds, metrics)."""
    args = [binary, "serve", "--model", model, "--device", device,
            "--port", str(port), "--host", "127.0.0.1"]
    if helper:
        args += ["--moe-expert-helper", helper]
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.time() + 600
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited early:\n{proc.stdout.read()[-2000:]}")
            try:
                get(f"http://127.0.0.1:{port}/health", timeout=5)
                break
            except Exception:
                time.sleep(2)
        started = time.time()
        answer = chat(port, prompt)
        secs = time.time() - started
        text = answer["choices"][0]["message"]["content"]
        return text, secs, metrics(port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="./target/release/fllm-rs")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--helper", default=None,
                    help="helper device spec (default: the same-card two-backend shape is printed only)")
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--prompt", default="Write three lines about why a second graphics card helps a mixture-of-experts model.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    plan_cmd = [args.binary, "plan", args.model, "--device", args.device]
    if args.helper:
        plan_cmd += ["--moe-expert-helper", args.helper]
    if args.dry_run:
        print("+", " ".join(plan_cmd))
        for helper in ([args.helper] if args.helper else []) + ["off"]:
            cmd = [args.binary, "serve", "--model", args.model, "--device", args.device,
                   "--port", str(args.port)]
            if helper:
                cmd += ["--moe-expert-helper", helper]
            print("+", " ".join(cmd))
        print("dry run: nothing started (docs/helper-card-plan.md section 1 is the one-card shape).")
        return 0

    planned = run(plan_cmd)
    print(planned.stdout[-2000:])
    if planned.returncode != 0:
        print(planned.stderr[-2000:], file=sys.stderr)
        return 1

    helper = args.helper or "off"
    text_on, secs_on, met_on = serve_once(args.binary, args.model, args.device, args.helper, args.port, args.prompt)
    text_off, secs_off, met_off = serve_once(args.binary, args.model, args.device, "off", args.port + 1, args.prompt)
    rows = met_on.get("fllm_expert_helper_rows", 0.0)
    bytes_in = met_on.get("fllm_expert_helper_bytes_in", 0.0)
    bytes_out = met_on.get("fllm_expert_helper_bytes_out", 0.0)
    print(f"model={args.model} primary={args.device} helper={helper}")
    print(f"answers equal: {text_on == text_off}")
    print(f"helper on : {secs_on:.2f}s for the question, rows={rows:.0f} bytes_in={bytes_in:.0f} bytes_out={bytes_out:.0f}")
    print(f"helper off: {secs_off:.2f}s for the question")
    if rows > 0 and bytes_in + bytes_out > 0:
        moved = bytes_in + bytes_out
        print(f"transfer floor: {moved:.0f} bytes over {rows:.0f} helper rows "
              f"({moved / max(rows, 1.0):.0f} bytes/row); effective rate bound "
              f">= {moved / max(secs_on, 1e-9) / 1e9:.2f} GB/s of wall time")
    print(f"gate: switched_off={met_on.get('fllm_expert_helper_switched_off', 0.0):.0f} "
          f"failures={met_on.get('fllm_expert_helper_failures', 0.0):.0f} "
          f"fallbacks={met_on.get('fllm_expert_helper_fallbacks', 0.0):.0f} "
          f"(off run: failures={met_off.get('fllm_expert_helper_failures', 0.0):.0f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
