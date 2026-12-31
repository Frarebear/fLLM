# Monitor: the live numbers of your server

Both the desktop app and the web Studio have a **Monitor** page (sidebar) over
`GET /v1/telemetry` (schema v1, [server-api.md](server-api.md)). It shows the numbers of the
server the window is connected to: with a remote server, the values of that machine, not of the
computer the window runs on.

## What it shows

- **Speed**: generation and prompt speed (tokens per second, over the last ten seconds), and the
  time to the first token (mean, median, p95, and how many requests stand behind them).
- **Models**: every loaded model with its running and waiting requests; today that is the one
  loaded model. When the model runs in a parallel group, its ranks on this machine (device,
  stage, layer range) are listed.
- **Requests**: running and waiting now, the held sequences (slot, state, prompt and generated
  tokens, age, rate; never any prompt text), and the recently finished requests (prompt and
  generated tokens, time to the first token, finish reason).
- **Graphics cards**: each card of the server's machine with load, memory used of total,
  temperature, power (and limit), clock (and peak), PCIe link and rate, and driver. Cards are
  grouped by machine, so several cards stay a scroll. A card with no sensors is said so.
- **This machine (the server's)**: processor (whole and per core class, and this process),
  memory (with a container limit named when one applies), this process's disk reads, and network
  in and out over the physical interfaces (named in `interfaces`), without double-counting bridges or a VPN.
- **Caches and speculation**: output and prefix cache hits and misses, speculation steps,
  acceptance and mean tokens per step, the expert cache where one streams from host memory, and
  where the model runs (layers on the card and on the processor, KV cache blocks).
- **Since the server started**: requests, prompt and generated tokens in all, uptime, ready or
  draining state.

Curves are drawn charts (average line with the bucket maximum as a band, drawn by time with gaps) and keep the chosen range: generation and prompt speed, waiting requests,
each card's load, power, temperature and memory, processor, memory, disk reads and KV-cache use. The range is 1 min, 5 min, 15 min, 1 h or 24 h (points are folded into
time buckets — wider buckets for wider ranges — numbers only, so the window's memory stays
constant over hours); the refresh interval is
1, 2, 5, 10 or 30 seconds. **Pause** stops polling at once; the settings are kept.

## Honest holes

A value the server could not read is `null` with a reason, and the page says
**not available: \<reason\>**, never 0: a card without a temperature sensor, a first sample
without a second reading for a rate, a peak clock a driver does not report. The time to the
first token says so until the first token of a request has been produced.

## Hints

Four rules, each shown only while it holds:

- a card's memory reaches 90 % of its total,
- 4 or more requests are waiting,
- a card is throttling: the driver names a thermal slowdown or a power brake (a power cap at
  the enforced limit is the card doing its job and never fires), or a busy card (load at least
  90 %) runs below three quarters of its peak clock. An idle card clocks down on its own and
  says nothing,
- a quarter or more of the model's layers run on the processor (or the whole model is on the CPU).

## Keys and cost

A full API key and a telemetry-only key both read the page; a refused key is explained on the
page with the two keys that work. A telemetry-only key therefore sees the recent-request
counters (token counts, timings, finish reason — never prompt or answer text) and the machine
name the cards are grouped by; start the server with `FLLM_HIDE_HOSTNAME=1` to report no name. The sampler thread of the server starts at the first poll and
stops ten seconds after the last one, and the page polls only while it is on screen and not
paused. Measured with a paired, randomised
design (Qwen3-0.6B Q4_K_M on the CPU, a busy build machine with load average 11 to 17,
24 blocks of the same work in random order, release binary, 2026-12-30): polling once
per second changed the chunk rate by +1.0 % (95 % interval ±7.3), twenty polls per
second by +2.9 % (±5.6) against no polling. In other words, on a busy machine even at
20 polls per second no slowdown was measurable, the resolution of the measurement
being about 6 percent. One telemetry answer takes about 1–2 ms (`probe_ms` in the
answer). No graphics card was present on that machine, so no card load number is
claimed.

## States

Server off (the page says it has nothing to show, with the connection error named), starting
("waiting for the first numbers"), no model loaded (the engine counters are 0 and the model
card says no model is loaded), error (a refused key, a wrong answer, a lost connection, each
named), and busy (running and waiting requests with their rows). The terminal monitor
(`fllm-rs monitor`) reads the same route and is unchanged.
