# Calibration: the fastest settings for this machine and model

`fllm-rs calibrate --model MODEL` measures the settings that depend on the machine with real
requests against the real engine, keeps a setting only when it is confirmed in fresh rounds
against the untouched default, and stores the result per model file and hardware
fingerprint. The next start applies it with one log line; `--no-calibration` ignores it,
`calibrate --undo` removes it, and options typed by the user always win.

```
fllm-rs calibrate --model MODEL [--quick|--thorough] [--undo] [--device ...] [--ctx N] [-- SERVE_ARGS...]
```

Serve flags after `--` are the user's own setup every candidate starts with (for
example `-- --threads 1` measures against that unusual start, and a better value
is confirmed against it and stored).

## What is measured

Each knob has its own serve flag, so a calibrated value is exactly what the user could type.
The default candidate of each knob is read from a running server started without the flag
(`serve` reports what it really chose on `/v1/models` and `/metrics`); the typed values
below are only the fallback when no server answered.

| Knob | Flag | How |
| --- | --- | --- |
| `threads` | `--threads` | decode rate around the server's chosen count |
| `prefill-threads` | `--prefill-threads` | prompt rate |
| `max-batched-tokens` | `--max-batched-tokens` | prompt rate (pieces at or above the measured prompt are left out) |
| `gpu-expert-cache` | `--gpu-expert-cache` | decode rate at 15/30/50/75 % of the experts (models with slots, on a device) |
| `num-speculative-tokens` | `--num-speculative-tokens` | decode rate, only where the user's own setup already speculates (its length, never a new method) |
| `kv-resident` | `--kv-resident` | decode rate at window sizes below the measured prompt (models that qualify, on a device) |

Every measurement runs for at least one second (by time, not by token count: a fast machine
finishes 24 tokens in about 10 ms, which is noise) and takes its rate from the server's own
`timings` with the real token counts and `ignore_eos`. Each request carries a fresh prompt,
so no cache answers a measurement. Rounds alternate between candidates one measurement at a
time (`A B B A …`, the farm measures one round of one candidate per call), so machine drift
lands on every value equally; during a confirmation the nominee's and the default's servers
stay alive together when free memory allows a second one (checked before it starts; an idle
server neither spins nor holds its threads busy), otherwise the farm restarts between rounds
with a warm-up. Knobs are measured in table order with the winners so far applied, and the
whole accumulated set is confirmed the same way against the untouched default at the end.

A calibration never changes an answer: every candidate is a placement or scheduling choice
whose results are identical by construction. Settings that round or skip are not candidates.

## How a value is kept

Every candidate is measured in interleaved sweep rounds (the order alternates, so machine
drift lands on every value the same number of times). The sweep's best is only a nominee:
it is kept only when it beats the default again in fresh confirmation rounds, by more than
the larger of 3 % and twice the fresh default's own spread, and wins the majority of the
paired confirmation rounds. Identical candidates therefore store nothing: with 5 % noise
the nominee is a different value each sweep, and fresh rounds regress it to the default.
The report shows every measured value, sweep and confirmation alike, plus the whole-set
confirmation. A stored `gpu-expert-cache` is not applied on a `--vram-elastic` start: the
elastic pool resizes at runtime on top of the planner's leftover, and that start wins.

Failure or Ctrl-C leaves the previous stored values untouched: the file is written once, at
the end, atomically (a temporary file next to it, then a rename). A candidate whose engine
crashes keeps the rounds it completed and cannot win.

## Stored values and applying them

One file per (model file identity, hardware fingerprint) in the fllm cache directory
(`$FLLM_AUTOTUNE_DIR`, else `$XDG_CACHE_HOME/fllm`, else `~/.cache/fllm`). The fingerprint
is the CPU model, the physical/logical counts, the memory size and the GPU name when
present, so two different machines never share a file. At the next start `serve` applies
the stored values (one log line naming them) unless `--no-calibration` or
`FLLM_NO_CALIBRATION=1` is given. A typed option always wins over the stored value. A stored
file from another engine version is ignored, and `calibrate` says so in one line at the
start before re-measuring.

`fllm-rs launch` offers a quick calibration before the first start of a local model file
without stored values (only in a terminal, only when asking).

## What it costs

One engine start per candidate session, several candidates per knob (both confirmation
servers stay alive when memory allows). On the quiet host used for the real runs below,
`--quick` (3 sweep rounds, 3 confirmation rounds, the fixed prompt corpus) took about
eleven minutes for the 0.5 B model, `--rounds` with two rounds about seven; the default
profile (5 rounds) roughly doubles that. The walk from a winner adds one confirming
pair per step. Every round's rate and the measurement count are in the calibration
report itself.
