# Card plan: the expert helper on real hardware

The expert helper (`--moe-expert-helper`, [multi-gpu.md](multi-gpu.md)) is built
and proven on CPU stand-ins. Nothing about its speed on real cards is measured
yet: the rows transfer over the bus, the helper's own kernel speed, and the
measured gate that keeps or drops the helper can only be judged on hardware.
This page is the exact run list for that measurement. Every number reported from
a run must name the card pair, the model file, the quantization and the raw log.

## 1. One card, two backends (the container-runnable shape)

Two backends on one card with separate budgets exercise the same code path as
two cards (the helper backend is created by spec, its pool by its own budget).
On a single CUDA card use two CUDA contexts via `cuda:0` and `cuda:1` is **not**
possible (one device) - use the Vulkan CPU stand-in or, on a Vulkan-capable
machine, two Vulkan devices. The exact commands:

```
fllm-rs plan MODEL.gguf --device vulkan:0 --moe-expert-helper vulkan:1
fllm-rs serve --model MODEL.gguf --device vulkan:0 --moe-expert-helper vulkan:1
fllm-rs serve --model MODEL.gguf --device vulkan:0 --moe-expert-helper 256
```

Check from the log and `/metrics`: primary slots and helper slots planned
(disjoint sum at most the routed total), `fllm_expert_helper_rows` grows with
decode steps, `fllm_expert_helper_bytes_in/out` are the rows transfer, and the
answers equal the same run without the helper (same seed, greedy).

Plan figures to record: primary slots, helper slots, average expert bytes, the
rows/bytes per token from the counters, and the wall time per token against the
no-helper run at the same number of primary slots.

## 2. Two cards (what only they can show)

The asymmetric pair that motivates the feature - a large primary and a smaller
helper, e.g. a 24 GB card with a 16 GB card, or a T4 (no BF16 path) beside a
newer card:

```
fllm-rs serve --model BIG-MOE.gguf --device cuda:0 --moe-expert-helper cuda:1
fllm-rs serve --model BIG-MOE.gguf --device cuda:0 --moe-expert-helper auto
fllm-rs serve --model BIG-MOE.gguf --device cuda:0 --moe-expert-helper off
```

Questions this answers that no stand-in can:

1. **Bus cost.** Bytes in/out per token are measured; divide the token-time
   difference (helper on vs the same experts on the processor) by the bytes to
   get the effective transfer rate of the row path on this pair (PCIe host
   round-trips versus peer transfers change the answer by an order of
   magnitude).
2. **Kernel speed on the helper.** The measured gate's ratio (helper seconds
   over processor seconds per batch) is visible indirectly: keep the helper
   `on`, run a mixed workload (code + prose, as Strata measures), and watch
   whether the gate switches it off (`[fllm-rs] expert helper switched off`
   log line, `fllm_expert_helper_switched_off` metric) and after how many
   batches.
3. **Conversion asymmetry.** A T4 helper with a BF16-capable primary (or the
   reverse): the helper pool must hold its own conversion; a layer whose
   formats the helper cannot take is refused at load (one log line) and runs
   primary-plus-processor. Compare answers with the helper on and off.
4. **Failure on real hardware.** Pulling the helper card (or making its memory
   vanish under load) mid-run: the request must continue on the processor with
   identical text, and the following request must work.

## 3. The floor table

For a decode step with `k` routed experts per token and `rows` tokens in the
batch, the helper path cannot beat:

| Term | Bound | From |
| --- | --- | --- |
| Row upload | `rows_helper * hidden * 4` bytes in | counters `bytes_in` |
| Partial-sum return | `rows * hidden * 4` bytes out (one vector per token; helper experts only) | counters `bytes_out` |
| Helper compute | helper experts' bytes / helper read speed | device bandwidth |
| Processor alternative | helper experts' bytes / host expert-read rate | policy CPU price |

The transfer terms set the floor for small batches: at decode (`rows = 1`) the
round trip is `2 * hidden * 4` bytes per token plus kernel launch latency on the
helper stream; at prompt pieces the per-row cost shrinks against the grouped
expert compute. The gate measures exactly this trade: it switches the helper off
when the measured helper batch time (transfer + compute) stops beating the
processor price of the same experts. A card run that keeps the helper on has
beaten the floor above; one that switches it off has measured it - either
outcome is the deliverable, and `auto` stays off until one shows a gain.

## 4. Acceptance

- Answers with the helper on byte-identical to the same run with it off
  (greedy, same seed), at decode rows, prompt pieces and multi-request batches.
- No expert resident on both devices at any logged point; slot counts in the
  serve log sum to at most the routed total.
- Counters move as documented (rows, bytes in/out, batches; failures/fallbacks
  only on injected failure).
- The gate either stays on for the whole mixed workload or switches off with
  its log line - never a silent slowdown.
- Reported numbers name card pair, model file, quantization, and the raw log.
