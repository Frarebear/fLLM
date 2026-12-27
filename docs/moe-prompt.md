# MoE prompts that do not fit: CPU share, large pieces, grouped ternary experts

When a mixture-of-experts model is larger than the card, a prompt piece has three costs:
the resident experts compute on the card, the missing experts travel over the bus once per
piece (or run on the processor afterwards), and the piece is cut small enough that each copy
serves few tokens. This page covers the three prompt changes for that case. They are
independent switches. Nothing here claims a measured card speedup yet: the card
measurements (grouped ternary kernels, the CPU share against streaming, large
pieces) are a separate run on a T4 or L4.

## What a prompt piece did before

| Path | What happened to a missing expert of a piece |
|---|---|
| Slotted layer, piece of at most `FLLM_HOST_STREAM_MIN` rows (32) | computed on the processor after the resident part (`moe_slots_split_host`, `gpu_expert_cpu_wants`) |
| Slotted layer, larger piece | streamed over PCIe once per piece, expert by expert (`moe_on_device_missing` through `host_linear`), then the device sum; where the backend cannot stream the format, computed on the processor afterwards |
| Whole-layer split (no slots) | the same streaming, per expert, in `moe_on_device` |

The resident part always ran first and the missing part waited for it; the processor sat idle
during the stream. Pieces were cut at `--max-batched-tokens` (512 by default, the planner
raising to 1024 or 2048).

## 1. CPU prompt share (`--moe-cpu-share auto|off|0..1`, `FLLM_MOE_CPU_SHARE`)

While the card computes its part, the processor computes some of the missing experts of the
same piece from the mapped file, so their weights do not travel over the bus. The split is
decided per layer from measured prices:

- streamed price of one expert: its bytes times the bus price (the policy's staging price,
  seconds per byte; default from a T4 host, then measured), plus the card compute of its rows;
- processor price of one expert: two terms, a read per byte paid once and a compute per
  routed row and byte (an expert with 8 rows costs more than one with 1). Both terms are
  fitted from measurements (`CpuPrice` in `moe_share.rs`): the policy's missing-expert
  timings carry the rows of every host pass, and the share's own timings fall back when the
  policy has none yet. The prices belong to the policy of the model, not to layer 0, so a
  model whose first layers are dense still prices its routed layers;
- an expert goes to the processor when the streamed price beats the processor price by the
  safety factor (1.25), and the walk stops where taking more would grow the layer time:
  the layer runs in the larger of the CPU part and the streamed part in parallel, so the
  split keeps the smallest maximum of the two. Only for pieces up to 3072 rows under `auto`,
  and only once at least 8 processor timings were measured;
- `Fixed(f)` ignores the prices and takes that share of the missing experts (by count and by
  rows, whichever is smaller), cheapest streamed saving first (most bytes per routed row).

The CPU part runs in a scoped thread beside the streamed part and uses the same host kernels
and sum order as the serial missing-expert pass (`moe_slots_host_inner`), so on the CPU
backend the result is the unshared one, checked by test at every slot budget. On a card the
two sides round differently, exactly as the decode split does today (section 7 of
[moe-streaming.md](moe-streaming.md)): the split computes the same sum the whole-layer path
computes, and a seeded run that must not depend on measured time gets fixed prices the same
way the promotion gate does (the policy prices; in the unit tests they are zero and `auto`
takes nothing until the share measured one). Counters on `/metrics`
(`fllm_moe_cpu_share_experts_total`, `_rows_total`, `_bytes_saved_total`,
`_cpu_seconds`) prove the share ran beside any timing.

Measured CPU price on a real quantized MoE (no card), with
`fllm-rs bench-kernel --op moe_expert_price --model FILE --rows N --threads T`: granite-3.1-1b-a400m-instruct in
Q8_0 (1.42 GB file, 1.67 MB per expert), release build on the processor (AMD EPYC, 10 threads
visible), one expert forward on the processor, best of five, at 4 and 10 threads:

| rows per expert | 4 threads (ms) | 10 threads (ms) |
|---|---|---|
| 1 | 0.026 | 0.021 |
| 2 | 0.041 | 0.037 |
| 4 | 0.100 | 0.073 |
| 8 | 0.133 | 0.126 |
| 16 | 0.178 | 0.251 |
| 32 | 0.344 | 0.331 |

Least squares over `secs = a*bytes + b*rows*bytes` at 4 threads gives a read term of
2.1e-11 s/byte and a row term of 5.8e-12 s per row and byte (at 10 threads 1.9e-11 and
6.1e-12; the 16-row point at 10 threads is the outlier). The effective per-byte price is
therefore 2.7e-11 s at 1 row, 4.4e-11 at 4 rows and 1.1e-10 at 16 rows. The built-in
policy default (1/8.8e9 s per byte, 1.1e-10) sits at the 16-row effective price, about
four times the 1-row price on this machine and format; the tiny F32 fixture price
(6.5e-9 s/byte) was F32 weights on a loaded host and does not transfer. With the safety
factor, the share pays when the bus is slower than about 30 GB/s at 1 routed row, 18 GB/s
at 4 rows and 7 GB/s at 16 rows: on PCIe 3.0 x16 (about 12 GB/s effective) it pays for
experts of up to 8 rows; on PCIe 4.0 x16 (about 24 GB/s) only for 1 to 2 rows; on PCIe
4.0 x4 (about 6 GB/s) and PCIe 3.0 x4 (about 3 GB/s) for every width measured; on PCIe
5.0 x16 (about 48 GB/s) for none. On a fast x16 link with wide experts the share does
not pay, and `auto` then takes nothing, which the balance walk shows instead of
overshooting the processor. The bus price its default is the policy's T4 staging
measurement; the card plan measures both on the card machine.

Floor (worked example, 48 layers x 128 experts, top-8, half resident, Q4_K_M at ~1.6 MB per
expert): streaming the missing half once per piece moves ~5 GB, ~0.8 s at PCIe 3.0 x16
effective (~6 GB/s); the share removes the shared experts' share of that floor. Strata
reports 20 to 35 % less prompt time at 512 to 1000 tokens for the same mechanism
(https://github.com/niko1221/strata); not measured here.

## 2. Large prompt pieces

For streamed experts a larger piece spreads each copy over more tokens. The piece now
follows the memory that is free after weights and KV, in the planner steps 512 / 1024 /
2048 / 4096 / 8192 (`backend/memory.rs::planned_piece`):

- the raise is only taken when the budget covers the wider scratch (`piece_scratch_bytes`,
  the planner's own estimate with its 512/2048 steps) after the dense weights, the protected
  KV pool and the overhead;
- it never lowers the expert-slot count (the slot budget is recomputed at the wider scratch
  and the raise stops before a slot would be lost), and never applies to an explicit
  `--max-batched-tokens`, an integrated device, or a model that fits completely;
- a running stream is not held behind a whole large piece: while a decoder runs, the
  scheduler caps one piece by the measured prompt rate (250 ms of piece,
  `prefill_chunk_cap_busy`). The rate is an exponential average over steps that carried
  at least half a pre-raise piece of prompt rows, so neither a long decode nor many short
  prompts can sink it. Before the first such step the cap is the pre-raise piece, and the
  pieces that run beside the stream teach it the rate; the cap arms only when this planner
  raised the piece and never goes below the piece in force before the raise (the user's
  `--max-batched-tokens` or the scheduler default). Alone, a prompt runs whole pieces.
  The cap is computed from the measured rate, and the rate falls as the piece
  shrinks (a streamed piece takes a fixed streaming time plus compute per row,
  so fewer rows spread the streaming worse). The loop still settles: with a
  piece time of `S + c*N` seconds the next piece is `0.25 * (0.9r + 0.1*N/(S+cN))`
  floored at the pre-raise piece, the sample `N/(S+cN)` saturates as the piece
  grows, and the exponential average damps every round by 0.9, so successive
  pieces contract onto a fixed point (at the floor when the streaming seconds
  alone exceed the gap budget). The unit test
  `busy_cap_settles_when_the_rate_falls_with_the_piece` simulates the loop over
  streaming-heavy, compute-heavy and interior cases, with and without a prompt
  measured before the stream, and asserts the settled band and the absence of a two-cycle.
  Measured beside a running stream (3000-token prompt, release, on the processor): LFM2-350M
  4.9 s alone, 5.1 s beside a fresh stream, 5.1 s after 60 s of decoding, 5.1 s after
  180 s; Qwen3.5-0.8B 9.5 s alone, 10.0 s beside a fresh stream, 9.9 s after 60 s,
  9.2 s after 180 s. Before the fix the same prompts took 8.1 s and 19.4 s at the late
  points (base: 5.1 s and 9.4 s).

Buffer sizing by rows: the planner scratch estimate (`piece_scratch_bytes`, the same
multipliers `plan_inner` reserves with) is the one reserve that grows with the piece.
The KV pool is sized by context and sequence count, never by the piece; recurrent
(LFM2, Qwen3.5 hybrid) state is per sequence and per layer, independent of the piece;
the logits buffer holds only the rows that are sampled (the last row of a prompt piece
and the decode rows), never one row per prompt token (`plan_inner`: "the logits of the
few rows that are sampled, not of every prompt token"). The host hidden-state copy of a
slotted prompt (`host_in`, rows x hidden) and the per-call CPU panels grow with the
piece on the host by construction. The MoE device path chunks its own intermediates by
`FLLM_MOE_CHUNK_MB` (256 MiB of per-pair buffers per chunk) whatever the piece; the CUDA
graph buckets stay at most 2048 rows, so a larger piece simply runs unrecorded there.
Tests cover pieces below, at and above each border (512, 1024, 2048, 4096, 8192) for the
planner, the scheduler cap beside a long prompt, and the slotted prompt lengths 1, 6, 31,
32, 48 and two-chunk prompts against the host run, plus the runtime test that a long
decode does not move the busy cap.

## 3. Grouped prompt kernels for the ternary formats (`FLLM_MOE_GROUPED_TERNARY=1`)

The grouped tensor-core path (`cuda/moe.cu`) already serves F16, BF16, Q4_0/Q4_1, Q5_0/Q5_1,
Q8_0, IQ4_NL, MXFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q2_0, the IQ1/IQ2/IQ3 families, NVFP4,
Q4Z/Q8Z (non-permuted), FP8B and the Q4Z-Marlin words (see
[moe-formats.md](moe-formats.md)). The formats of real MoE files that fell back to one call
per expert were:

| Format | Before | Now |
|---|---|---|
| TQ1_0 (34), TQ2_0 (35), 256 ternary values per block | per-expert (`decode16` decoders existed for the dense kernels, never grouped) | grouped through the same `decode16` path, behind `FLLM_MOE_GROUPED_TERNARY=1` |
| Q4ZP / Q8ZP (permuted, `0x8000_0014..16` / `1C..1E`) | per-expert | unchanged: the permutation table per tensor has no grouped layout yet |
| FP8M (`0x8000_0020`, row scales) | per-expert | unchanged: the grouped kernel does not apply row scales |
| EXL2 / EXL3 | per-expert | unchanged: whole-matrix blobs, no grouped kernel |

TQ support is in both kind tables (`cuda/moe.cu` supported set and dispatch, the Rust
`grouped_kind`/`grouped_supported` with the 256-value width), the raw-block slot arm and the
grouped arena arm. It is off by default and `auto` never chooses it: no card has run it yet.
The counter `fllm_moe_grouped_ternary_launches_total` proves a launch ran. Kernel arithmetic
is checked on the host against a per-value copy of the TQ block loops (every value of both
formats, including the TQ1_0 regions past 160/240, and a second block) in `quant_extra`
tests; the Rust side is linted with the fake CUDA toolkit. A card run (old and new
alternating at 512, 1024, 4096 and 16384 prompt tokens on an MoE file whose experts
do not fit, with the floors) decides the default.

## Budget table (CPU parts measured here; card parts from the plan)

| Part | Floor | Measured here | Gap |
|---|---|---|---|
| CPU share processor time | shared bytes x (read + rows x row term) | granite Q8_0 on the processor: read 2.1e-11 s/B, row 5.8e-12 s/row/B at 4 threads | the policy fits both terms per model from its own host passes; the card plan re-measures on the card machine |
| Piece scratch reserve | `rows x (hidden x 36 + ff x 20) x 4 B` at 8192 | planner arithmetic, tested | none on the CPU side |
| Streamed bytes per piece | missing experts x expert bytes / link | counters (`bytes_saved`) | card only (plan) |
| Ternary grouped compute | 2 x rows x cols x tokens FLOP / sustained FP16 rate | host-copy arithmetic exact | card only (plan) |

## Switches

- `--moe-cpu-share auto|off|0..1` (`FLLM_MOE_CPU_SHARE`): the CPU prompt share. `auto`
  (default) shares only what the measured prices pay for; `off` streams or runs missing experts afterwards, no share.
- `--max-batched-tokens N`: an explicit value is honoured as typed; the automatic planner
  raise applies only without it.
- `FLLM_MOE_GROUPED_TERNARY=1`: grouped ternary prompt experts. Off by default until the
  card plan measures a gain.
