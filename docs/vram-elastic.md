# Elastic VRAM: giving the card back while the model runs

With `--vram-elastic`, the server can give device memory back to other programs (a game, a
second model) and take it again, without a restart and without a changed answer. Only the
hot-expert slot pool moves: the dense weights, the KV cache and the prompt buffers stay, so
the server never gives back "everything". The experts of a released segment run on the
processor through the existing split forward, between token steps, never in the middle of
one.

## The call

```
POST /v1/vram  {"reserve_mib": N}             keep N MiB of the card free
POST /v1/vram  {"reserve_mib": 0}             take everything back
GET  /v1/vram                                what is mapped right now
```

`--vram-reserve-mib N` at start applies the same reserve once the model is up. The route
takes the same rights as the other `/admin/*` routes (this machine, or a key with the admin
right). `reserve_mib` must be a whole number of MiB; anything else is a 400. A `device`
field, when present, is the ordinal inside the model's backend (the number shown
to the user as `cuda:N`), and naming another device than the model's is refused
with its value named (this server serves one device). The free figure a resize
sizes itself from is asked from the model's own backend on the worker thread at
the moment of the resize (`Backend::free_device_bytes`), never from the device
inventory: the inventory numbers every backend's devices in one list with the CPU
host row at index 0, while a backend's device number is the ordinal inside that
backend, so an inventory row would size a grow-back from host RAM. Only CUDA and
the CPU stand-in can hold a slot pool at all; CUDA reports its free memory, the
CPU stand-in (and every other backend, which refuses elastic resizes above)
answers 0: a grow-back then refuses with 400 naming the backend and device
("cannot report the free memory"), never a guessed figure, while a shrink needs
no figure and still frees the reserve.

Answers:

| Case | Status | Body |
| --- | --- | --- |
| Done (or nothing to do) | 200 | `status`, `elastic`, `backend`, `device`, `reserve_mib`, `expert_slots`, `expert_slots_total`, `expert_cache_mib`, `expert_cache_total_mib`, `delta_bytes`, `slots_affected`, and `note` when only part applied |
| The model has no slot pool (dense, or 0 slots) | 400 | the reason: there is nothing to give back |
| Elastic is off (no `--vram-elastic`) | 400 | start with `--vram-elastic` |
| Another backend than CUDA/CPU | 400 | the backend named |
| A resize is already running | 409 | `a VRAM resize is already running` |
| Bad `reserve_mib` / `device` | 400 | the reason |

A shrink never goes below a floor of 128 slots (or the whole pool when it is smaller). At
the floor the call still answers 200 with a `note` saying how much was given back; compare
`expert_cache_mib` with `expert_cache_total_mib` to see the pool is whole again after a
grow-back. Segments are 512 MiB of slot buffers, released whole, coldest first (the experts
routed least often go first, so the shrink costs the least speed). A grow-back maps segments
again while the free device memory beyond the reserve allows, and adaptation refills them
with the hottest missing experts.

## How it works

The pool's slots are separate device allocations (one per projection), grouped into segments
by their byte size. A shrink, between token steps on the worker thread: cancels the staged
promotions of the segment, makes its experts missing in the policy and the device pointer
tables, synchronizes the device, then frees the buffers. A grow-back allocates the segment's
buffers afresh from the sizes recorded at install (a whole segment before any of it is
marked live, so a failed allocation leaves the segment released and the pool consistent),
marks them in the policy, and lets adaptation fill them.

Separate allocations, not CUDA virtual memory (`cuMemCreate`/`cuMemMap` over one reserved
range): stable addresses across a shrink/grow cycle would buy nothing here, because the
pointer tables are rewritten on every promotion already, and separate allocations free and
reallocate through the one allocation call on every backend (Strata's virtual-memory
segments are the design reference; see THIRD_PARTY.md). A path that never ran on a card is
not chosen by default: `--vram-elastic` is off by default (the CPU stand-in proves the
logic; a card run proves the CUDA path).

State after an error in the middle: consistent, nothing leaked. Each segment lands wholly
or not at all; a segment whose table rewrite fails keeps its buffers and its experts
(rolled back in the policy and the tables); a failed grow-back allocation frees its partial
allocations and stays released. The route answers the error with its status and the reason.
A failed device synchronization before the free rolls the segment back the same way (the
call answers 200 with the kept segment named, never a half-released pool).

A stored calibration `gpu-expert-cache` is not applied on a `--vram-elastic` start: the
elastic pool resizes at runtime on top of the planner's leftover, so a share measured
without elastic must not shrink it (a typed `--gpu-expert-cache` still wins over both).
The prompt-piece planner (`planned_piece`) raises a piece only against a budget that
pays for its scratch (`overhead_bytes` carries no piece scratch, so nothing is counted
twice), and a calibrated `max-batched-tokens` counts as the user's decision there, like
a typed one. An elastic shrink only grows the free figure, and a grow-back re-maps
segments only within the live free memory beyond the reserve, so a raised piece's
scratch stays paid for at every budget the resize can leave behind.

## The vision tower

The tower normally runs on the host in this build (see `serve.rs`: CUDA builds keep it on
the host; a wgpu build can take its projections). `--vision-idle-unload SECONDS` drops a
loaded tower after that idle time and reloads it at the next picture: not started at the
first picture is wrong here (the tower is part of the model load), so the flag only governs
the drop. Only the runtime's session slot holds the tower between requests (the HTTP
state mirrors it weakly, and the start config carries only its source), so the drop
really frees it — measured on an 801 MiB mmproj: the mmproj mapping and its ~800 MiB of
file pages leave with the drop (total RSS falls by about 1 GiB on the unload, stable
over repeated rounds), and for an in-model tower its tensor pages are paged out of the
shared model mapping (`MADV_PAGEOUT` on `v.hf.*` ranges only); the freed heap is
trimmed back to the OS, and while the flag is armed the allocator returns freed encoder
buffers promptly (a 64 KiB trim threshold and a 128 KiB mmap threshold, glibc only). The
next picture reloads it with the start's threads and device. While unloaded,
the model's capabilities still answer vision (the ability belongs to the model, and a
picture reloads the tower), and a reload that fails (a deleted or replaced mmproj) refuses
that picture with the reason named, never a crash and never a silent no-picture answer.
An encode in progress is not idle: the tower is not dropped under it, and a picture that
arrives while the drop is in flight keeps the tower it upgraded and answers; the next
unload still frees it. Off by default (0).

## Speed note (the floor)

A shrink costs decode speed exactly in proportion to the experts it takes off the card:
their host time replaces the card time. There is no cheaper floor to prove for the shrink
itself (the bytes freed are the bytes freed); the grow-back cost is one allocation per
segment plus the refills adaptation chooses, bounded by the round byte budget.
