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

Decode is measured on a fixed corpus of ordinary chat prompts (explanation, code, list,
translation, summary, follow-ups), each answered at its natural end (`max_tokens` 160 is a
ceiling, never a forced continuation — a forced 4096-token loop measures speculation
acceptance on repetition, not chat speed). Every candidate answers the same prompts in the
same round, so rounds pair up prompt for prompt, and the rate is the sum of tokens over the
sum of seconds from the server's own `timings`. A reply without `timings` (a cached reply
answers exactly that way) is a measurement error, never a skipped sample: calibration
servers start with both caches off through the real switches (`FLLM_OUTPUT_CACHE=off`,
`FLLM_PREFIX_CACHE=off`), so a repeated prompt is computed again. A prompt round is a
fixed set of length classes — about 32, 128 and 512 words plus the profile's long
prompt (several requests at the short lengths, so their timings are stable) — because a
larger prefill pool routinely wins on long prompts while losing on short ones (measured
on the quiet host used below: 16 threads against 8 lost 12.7 % on 30-token prompts and
won 6.6 % on 1500-token ones). Every class is judged on its own: a value is kept only
when the total wins by its margin and no length class loses by more than its margin; the
whole-set check judges the prompt kind the same way.

The engine's own pool switch mirrors this: batches of at least 8 rows run on the larger
prefill pool when one exists (`PREFILL_ROWS` in `rust_decoder.rs`). Measured on the
quiet host below (three servers alive at once, shuffled order, paired evaluation, an
identical-arguments server as the noise control; prompt pieces of 8..1024 rows), the
larger pool won at **every** row count on both models (Qwen2.5-0.5B, 4 decode threads
against 8 prefill: +59 % at 8 rows to +74 % at 128 and +67 % at 1024, 12/12 or 5/5 paired
wins; LFM2-350M, 3 against 6: +68 % at 8 rows to +88 % at 1024), while the control's
paired-median noise stayed within a few percent. There is no crossover to implement:
the constant stays 8, and calibration's per-class rule above is what protects short
prompts when a larger pool is offered as a candidate value. The prompt-rate text is
varied prose (distinct sentences, rotating passages), because MoE routing and prefix
structure depend on the text. Rounds alternate between candidates one measurement at a
time (`A B B A …`, the farm measures one round of one candidate per call), so machine drift
lands on every value equally; during a confirmation the nominee's and the default's servers
stay alive together when free memory allows a second one (checked before it starts; an idle
server neither spins nor holds its threads busy), otherwise the farm restarts between rounds
with a warm-up. Every request carries a `cache_salt` of its own: suffix speculation, which is on by default, drafts
from the answers of earlier requests, and a fixed corpus would otherwise be computed once and then
replayed (measured on Qwen2.5-0.5B Q4_K_M with 8 threads: 243 instead of 140 tokens/s, and a gain
of 15 to 20 % for a draft length of 16 that disappears with new questions). The report prints the default's
own spread in its sweep rounds and in its confirmation rounds. The machine's own default is always among the candidates, and a confirmed
winner is walked further in the same direction (each step freshly confirmed) until a step
stops winning. Thread candidates, the walk and the defaults are capped at what this process may use
(logical CPUs, affinity and container quota, `cpu_topology::automatic_cap`); a piece walk is capped by
8192 and by the measured prompt, a speculation-depth walk by the serve range. Knobs are measured in table order with the
winners so far applied, and the whole accumulated set is confirmed against the untouched
default in **both** kinds (decode and prompt): it is kept when at least one kind a kept
knob belongs to wins by its margin and no kind loses by more; a win bought with a loss in
the other kind drops the winning kind's knobs and salvages the loser's instead of throwing
everything away.

A calibration never changes an answer: every candidate is a placement or scheduling choice
whose results are identical by construction. Settings that round or skip are not candidates.

## How a value is kept

Every candidate is measured in interleaved sweep rounds (the order alternates, so machine
drift lands on every value the same number of times). The sweep's best is only a nominee:
it is kept only when it beats the default again in fresh confirmation rounds, by more than
the larger of 3 % and twice the fresh default's own spread, and wins the majority of the
paired confirmation rounds. Identical candidates therefore store nothing: with 5 % noise
the nominee is a different value each sweep, and fresh rounds regress it to the default.
`calibrate --aa N` measures the false-store rate directly: N confirmations with identical
arguments on both sides (decode and prompt), reporting how many would have been kept. At
three confirmation rounds the battery kept 2 of 30 prompt confirmations and at five it
kept 3 of 30 decode confirmations; `--quick` therefore uses seven confirmation rounds
(the sweep keeps three, it only nominates).
The report shows every measured value, sweep and confirmation alike, the rounds and
measurement counts used, plus the whole-set confirmation in both kinds. A stored
`gpu-expert-cache` is not applied on a `--vram-elastic` start: the elastic pool resizes
at runtime on top of the planner's leftover, and that start wins.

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
`--quick` (3 sweep rounds, 7 confirmation rounds, the fixed prompt corpus) took about
fourteen minutes for the 0.5 B model (at the earlier five-round profile: about eleven); the default profile (5 sweep rounds) roughly doubles
that. The walk from a winner adds one confirming pair per step. Every round's rate and
the measurement count are in the calibration report itself.
