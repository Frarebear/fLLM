# Calibration: the fastest settings for this machine and model

`fllm-rs calibrate --model MODEL` measures the settings that depend on the machine with real
requests against the real engine, keeps a setting only when it beats the default by more
than 3 % beyond the measured noise, and stores the result per model file and hardware
fingerprint. The next start applies it with one log line; `--no-calibration` ignores it,
`calibrate --undo` removes it, and options typed by the user always win.

```
fllm-rs calibrate --model MODEL [--quick|--thorough] [--undo] [--device ...] [--ctx N]
```

## What is measured

Each knob has its own serve flag, so a calibrated value is exactly what the user could type:

| Knob | Flag | How |
| --- | --- | --- |
| `threads` | `--threads` | decode rate around the policy count |
| `prefill-threads` | (thread choice) | prompt rate |
| `max-batched-tokens` | `--max-batched-tokens` | prompt rate at 128..4096 |
| `gpu-expert-cache` | `--gpu-expert-cache` | decode rate at 15/30/50/75 % of the experts (models with slots) |
| `num-speculative-tokens` | `--num-speculative-tokens` | decode rate with suffix speculation (changes no answer) |
| `kv-resident` | `--kv-resident` | decode rate at window sizes (models that qualify) |

A calibration never changes an answer: every candidate is a placement or scheduling choice
whose results are identical by construction (the slot pool's logits do not depend on the
budget; speculation verifies its drafts; thread counts only split work). Settings that round
or skip are not candidates.

## How a value is kept

Every candidate is measured in interleaved rounds against the default (the order alternates,
so machine drift lands on every value the same number of times; one engine start per
candidate). The default profile is 5 rounds. The median of a candidate's rounds decides,
with two guards: it must beat the default's median by more than 3 %, and it must beat the
default in more than half of the paired rounds. Noise keeps the default. The report shows
every measured value.

Failure or Ctrl-C leaves the previous stored values untouched: the file is written once, at
the end, atomically (a temporary file next to it, then a rename). A candidate whose engine
crashes keeps the rounds it completed and cannot win.

## Stored values and applying them

One file per (model file identity, hardware fingerprint) in the fllm cache directory
(`$FLLM_AUTOTUNE_DIR`, else `$XDG_CACHE_HOME/fllm`, else `~/.cache/fllm`). At the next start
`serve` applies the stored values (one log line naming them) unless `--no-calibration` or
`FLLM_NO_CALIBRATION=1` is given. A typed option always wins over the stored value. A stored
file from another engine version is ignored (re-measure after an update).

`fllm-rs launch` offers a quick calibration before the first start of a local model file
without stored values (only in a terminal, only when asking).

## What it costs

One engine start per measurement. `--quick` (3 rounds, 24 decode tokens) takes about a
minute for a small model; the default (5 rounds, 48 tokens) a few minutes; `--thorough`
(7 rounds, 96 tokens) longer. The budget table for the real runs is in the calibration
report itself (every round's rate) and in `docs/card-plan-vram-tune.md` for the card side.
