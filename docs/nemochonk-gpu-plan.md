# GPU plan for NemoChonk (GDP kernels and the MTP head)

Status: plan only. NemoChonk-Nano-95B-A7B runs on the CPU today (the device
gate in `rust_decoder.rs` keeps the whole model on the processor and says so
for `--device cuda` and for `auto`). This page lists what a device backend
needs, in the order it would be built, with the shapes from the real file and
the floor each kernel has to reach. Nothing here is implemented yet.

## Shapes (real file)

- Hidden 3072, vocabulary 262144, 3 hyper-connection streams.
- GDP layer: 24 heads, key dim 128, value dim 64, 3 householder steps,
  convolution kernel 4 over 9216 channels (q 3072 + k 3072 + v 1536 per step
  block layout in the checkpoint), decay `exp(a * softplus(alpha + dt_bias))`
  clamped to [decay_min, 0] only when `decay_min < 0`.
- MQA layer: 16 query heads, 1 KV head, head dim 256/256, indexer with
  4 heads, key dim 128, `top_k` 2048.
- MoE layer: 512 routed experts, 10 used, 1 shared, latent 768, expert
  feed-forward 4096, squared-ReLU activation with the tanh clamp at 16
  (`16 * tanh(x / 16)`, then ReLU, then the square; maximum 256).

## Kernels, in build order

1. **GDP recurrence (decode).** One kernel over (head, step) tiles: per head,
   decay the 128x64 state, run the 3 delta-rule steps (L2-normalised key and
   query, `x / sqrt(sum x^2 + 1e-6)`), read out with scale `1/sqrt(128)`.
   The CPU kernel (`cpu_gdp.rs`, reusing the `cpu_delta` step) is the
   reference: one pass over the state per step where the order allows it,
   values are zero beyond `v_head_dim` (64), so the state is 128x64, not
   128x128. On the device: one workgroup per head, the state in local memory
   (24 heads x 128 x 64 x 4 B = 786 kB per layer per sequence — too big for
   shared memory on a T4 (48 kB/SM usable), so the state stays in global
   memory and each step streams it once: 3 steps x (decay + update + read)
   x 786 kB ≈ 4.7 MB read+write per token per GDP layer. At a sustained
   250 GB/s that is 19 µs; with 30 GDP layers ≈ 0.57 ms/token.
2. **GDP convolution (depthwise, kernel 4).** The host path convolves 9216
   channels with a 4-tap depthwise kernel and a short history. On the device
   this is a small elementwise kernel over channels x positions; the history
   (3 past rows per channel) sits in the per-sequence state. Cost is memory
   bound: 9216 x 4 B x 2 (read+write) per token ≈ 74 kB — negligible next to
   the projections.
3. **MQA with indexer.** The host path scores the indexer keys, keeps the
   top `top_k` only when the cache is longer than `top_k`, and attends
   densely otherwise. Device version: score kernel (4 indexer heads x
   key dim 128 per position), a top-k selection (only above the threshold),
   then the ordinary attention over the selected keys. The selection must
   reproduce llama.cpp's tie behaviour or document the deviation; ties are
   measure-zero on real weights but decide the argmax on near-ties.
4. **Hyper-connections.** Static mix, read and write over 3 streams. The mix
   matrix is diagonal in every real file found so far, so the fast path is
   an in-place scale per stream plus the write add; the general 3x3 mix
   stays for files that use it. Cost: 3 x 3072 floats read+write per
   sub-layer — negligible.
5. **MoE.** Routing on the host (sigmoid scores, bias in score space,
   group-limited selection), experts through the existing fused expert
   queue (`Linear::forward_experts`), shared expert always on. No such
   kernel is needed beyond the queue the CPU path already uses; the latent
   down/up projections are ordinary linears. The squared-ReLU activation
   with the tanh clamp at 16 needs a device elementwise kernel (or the
   fused gate-up path with the clamp folded in).

## MTP head

The checkpoint carries MTP tensors; conversion drops them and says so. A
device MTP needs: the MTP embedding/norm/heads (`mtp.*` in the llama.cpp
layout), one extra forward of the trunk's last hidden state through the MTP
layer, and the usual verify path. Shapes follow the llama.cpp converter
(`conversion/nemochonk.py`); the plan is to convert them in the checkpoint
plan first (with a byte comparison against llama.cpp's converter on the
random model), then run the head on the host decoder, then on the device.
The expected gain is speculation depth 1 (verify 2 tokens per pass) — worth
about 1.5-1.8x decode at the same per-token cost only if the draft quality
holds; measure before keeping it on by default.

## Floors

Budget per generated token on the full model (93 layers, MXFP4 experts,
10 of 512 active): expert weights dominate the bytes. Roughly 10 experts x
(768 x 4096 x 2 matrices) x 0.55 B (MXFP4) ≈ 35 MB per MoE layer, times the
MoE layers, plus the dense and GDP projections. On a T4 (320 GB/s peak,
~250 GB/s sustained) the floor for decode is set by those bytes; on an
RTX 4090 (1008 GB/s peak, ~800 GB/s sustained) by the same bytes at about
3.2x the T4 rate. The GDP recurrence floor above (0.57 ms/token on a T4)
is small next to the expert bytes — GDP is not the bottleneck; getting the
expert queue to stream at bandwidth is. Prompt processing is compute
bound in the projections (the CPU numbers in `docs/model-coverage.md` are
the baseline to beat).

## Order of work

1. Convert the MTP tensors (byte-compared), run the head on the host path,
   measure draft acceptance on the real slice.
2. GDP decode kernel + convolution on CUDA, checked against `cpu_gdp` on
   the tiny fixture and the real-shaped random model.
3. Hyper-connection fast path (diagonal mix) on the device.
4. MQA + indexer selection on the device, top-k tie behaviour documented.
5. Lift the device gate phase by phase; the host path stays the reference
   for every phase.
