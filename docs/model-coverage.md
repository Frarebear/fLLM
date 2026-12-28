# Model and format coverage

Audit of 2026-10-30 (code, `scripts/hf_golden.py` fixtures, transformers 5.22.1 as reference). Three parts: the
architecture matrix (what runs where and how it was verified), the quantization / checkpoint formats, and the older
snapshot against the open models listed on artificialanalysis.ai (further below). The checklist against the vLLM / SGLang
registries is [model-coverage-vllm.md](model-coverage-vllm.md); the per-family tensor and config notes are in
[architectures.md](architectures.md).

## How to read the matrix

Columns CPU / CUDA / Vulkan / HIP / Metal say what the decoder does for the layer types of the family. They are **not**
measurements: hardware evidence is listed separately under "Runs on real devices" and everything else is the code path.

* **D** the layer types have device kernels in that backend (compiled; see [backends.md](backends.md) for what ran).
* **H** some layers run on the host between device layers (`layer_host_reason`, [gpu-backends.md](gpu-backends.md) section 3a):
  the model runs, the host part is not accelerated.
* **C** CPU path (the reference path) only.

Verified column:

* **T** the converted tiny random checkpoint of that architecture gives the same logits as `transformers` for every
  position (`scripts/verify_architectures.py`, relative difference below 2e-3, the table shows the measured value). Where
  the model lives in remote code, the reference is that code. Cached/batched decoding is covered by
  `scripts/verify_generation.py` for the recurrent families only.
* **T+G** as T and a real GGUF file of the family was compared with llama.cpp.
* **R** a real (small) checkpoint was run.
* **L0** mapped and compiled, no reference comparison: it may still fail on a real checkpoint.
* **N** not supported; the converter refuses with the reason.

## Decoder-only language models

| Architecture (HF `model_type` / GGUF arch) | Checkpoint / GGUF | CPU | CUDA | Vulkan | HIP | Metal | Verified |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Llama 1-3, Mistral, Mixtral, Yi, Vicuna, DeepSeek-R1-Distill-Llama (`llama`, `mistral`, `mixtral`) | safetensors, GGUF | D | D | D | D | D | T 2e-4 (also `llama_wide` 1e-3, `mistral_swa`) |
| Ministral 8B (`ministral` / released `mistral` with a sliding/full pattern) | safetensors | D | D | D | D | D | T 1.2e-6 tiny (direct and converted); real 2-layer slice: converted full row 1.3e-4, greedy 32/32 (see below). Permanent recorded-logit fixture `ministral_tiny_matches_recorded_logits` (testdata, hf_golden.py). llama.cpp has no Ministral converter class |
| Ministral 3 / Mistral Medium 3.x (`ministral3`) | safetensors, GGUF | D | D | D | D | D | T 1.9e-4 |
| Helium (`helium`, interleaved rotary pairs) | safetensors | D | D | D | D | D | T 1.5e-6 tiny; real `kyutai/helium-1-preview-2b` (4.35 GB, declares `helium`, rope theta 100000) run in full below (converted F32 row 3.9e-5, greedy 32/32, tokenizer ids equal on 5 of 5 texts). Permanent recorded-logit fixture `helium_tiny_matches_recorded_logits`. llama.cpp has no Helium converter class |
| CWM (`cwm`, Llama-3 rope, sliding/full pattern) | safetensors | D | D | D | D | D | T 1.5e-6 tiny; real `hf-tiny-v2/tiny-random-CwmForCausalLM` full row 1.5e-7, greedy 32/32 (see below). Permanent recorded-logit fixture `cwm_tiny_matches_recorded_logits`. llama.cpp has no CWM converter class; the released checkpoint (`facebook/cwm`, 32.6 GB, gated) was not run |
| HyperCLOVAX (`hyperclovax`, MuP multipliers, peri-layer post norms) | safetensors | D | D | D | D | D | T 7.5e-7 tiny; real Think-14B 2-layer slice full row 3.8e-5, greedy 32/32, and the 0.5B repo greedy 40/40 (see below). Permanent recorded-logit fixture `hyperclovax_tiny_matches_recorded_logits`. llama.cpp has no HyperCLOVAX converter class |
| NanoChat (`nanochat`, parameter-free norms, squared-ReLU MLP, flipped rotary, logit soft cap default 15.0) | safetensors | D | D | D | D | D | T 9.5e-7 tiny; real students/d20 and dnakov/d20 full rows 7.6e-5 / 6.1e-5, greedy 32/32 both, and the authors' gpt.py variant (Nekochu d24 slice) row 5.8e-5, greedy 32/32 (see below). Permanent recorded-logit fixture `nanochat_tiny_matches_recorded_logits`. llama.cpp has no NanoChat converter class |
| Baichuan 1/2 and M1 (`baichuan`: 7B rotary + NormHead, first-gen 13B ALiBi with a plain head, Baichuan2 13B ALiBi with a NormHead; `baichuan_m1`: per-layer geometry, window-2 K/V convolution) | safetensors, GGUF | D | D | D | D | D | T 1.4e-6 tiny direct and converted; T+G 6e-7 on the permanent llama.cpp fixture `baichuan-f32.gguf` (32-layer released shape, 389 KB). Baichuan2/M1 NormHead rows are scaled by 1/\|w_i\| on the logits at decode time for this converter's files and direct loads; llama.cpp files keep the raw rows its graph uses. Permanent fixtures: `baichuan_tiny_matches_recorded_logits` and the llama.cpp fixture above. Real Baichuan2 7B/13B slices: converted rows 1.4e-5 / 2.1e-5, greedy 32/32 both (see below). Baichuan-M1 calculated: tiny (authors' code, seed 7) rows at 1.2e-6 direct and converted batch and stepped, and the first two layers of the released 14B as a slice (converted row 1.4e-5, greedy 32/32); permanent fixture `baichuan_m1_tiny_matches_recorded_logits` |
| BitNet b1.58 (`bitnet`: relu2, attention and FFN sub-norms) | safetensors (dense and HF-packed ternary), GGUF `bitnet` and the BitNet fork's `bitnet-b1.58` (I2_S) | D | D | D | D | H (sub-norms use the ordinary RMS norm; not run on Metal) | T 2.7e-4 dense, 2.4e-4 packed; R: the real I2_S GGUF against transformers 5.2e-3 (see below); direct safetensors by token id 2.3e-5 on the scaled tiny fixture (prompt lengths 1/2/4/12/40, batch and token by token) |
| DiffLlama (`diffllama`: differential attention, value width twice the head width) | safetensors, GGUF `diffllama` | D | D | D | D | D | T 1.7e-4 (tiny fixture, transformers 5.24); direct safetensors by token id on the committed scaled fixture and on the real kajuma/DiffLlama-1B (semantics verified against the transformers source; numbers in the llama.cpp-converter table) |
| Granite 3/4 dense, Granite SWA (`granite`, `granite_swa`) | safetensors, GGUF | D | D | D | D | D | T 8e-5; `granite_swa` 8e-5 with a generic probe config |
| Qwen 1 (`qwen`), Qwen2/2.5 (`qwen2`), Qwen3 (`qwen3`), Qwen-VL text parts (`qwen2_vl_text`, `qwen3_vl_text`) | safetensors, GGUF | D | D | D | D | D | T 7e-5 / 1.5e-4 / 1.6e-4; T+G for Qwen3 |
| Gemma 1/2/3, VaultGemma (`gemma`, `gemma2`, `gemma3_text`, `vaultgemma`) | safetensors, GGUF | D | D | D | D | D | T 2.2e-4 / 2.4e-4 / 4.6e-4 / 6.4e-6 (VaultGemma re-measured direct and converted at 1/2/4/12/40 positions, transformers 5.27; permanent fixtures `vaultgemma_fixture_runs_on_the_host` and the direct-load path) |
| Gemma 3n, Gemma 4 dense and MoE (`gemma3n`, `gemma4`) | safetensors, GGUF | D | H (AltUp, per-layer embeddings: the whole model runs on the host) | H | H | H | T (transformers 5.19, `scripts/verify_gemma4.py`; not re-run on 5.22) |
| Muse Glimmer (`muse-glimmer`) | safetensors, GGUF | D | D | D | D | D | T+G 6e-4 |
| Phi-1/2/3/3.5/4-mini (`phi`, `phi3`, LongRoPE), Phi-3.5-MoE (`phimoe`) | safetensors, GGUF | D | D | D | D | D | T 7.7e-5 / 2.1e-4 / 3.3e-4 / 2.0e-4 |
| OLMo 1/2/3 (`olmo`, `olmo2`, `olmo3`), OLMoE, FlexOlmo | safetensors, GGUF | D | D | D | D | D | T 1.9e-4 .. 4.1e-4 |
| OLMo hybrid (`olmo_hybrid`, gated DeltaNet + attention) | safetensors | D | D | D | H | D | T 2.1e-4 |
| Cohere / Command-R, Command-A (`cohere`, `cohere2`, `cohere2_moe`) | safetensors, GGUF | D | D | D | D | D | T 1.3e-4 .. 1.6e-4 |
| StarCoder2, GPT-NeoX/Pythia, StableLM, GPT-J, GPT-2, GPT-Neo, GPT-BigCode, OPT, Falcon (1/2), Bloom, MPT | safetensors, GGUF | D | D | D | D | D | T 4e-5 .. 2.2e-4 (all fixtures); | T 4e-5 .. 2.2e-4 (all fixtures); direct safetensors by token id on the committed scaled fixtures and on real checkpoints (gpt-neo-125m, opt-125m/350m/1.3b, galactica-125m continuations equal transformers; numbers in the llama.cpp-converter table below). MosaicGPT (`mosaic_gpt`, flat config keys, plain geometric ALiBi slopes) and Replit v1/v1.5 (grouped-query shape rule) run as `mpt`. Permanent fixtures in `rust/engine/testdata/classic/` (`classic_fixtures` test) |
| GLM-4 / GLM-4-0414 (`glm`, `glm4`), ChatGLM2/3 (`chatglm`) | safetensors | D | D | D | D | D | T 1.4e-4 / 2.3e-4; the `chatglm` fixture needs the model's remote code and does not build with transformers 5.22 (earlier run 3.2e-4) |
| Nemotron-4 (`nemotron`), InternLM2/3, XVERSE, Orion, Solar, MiMo (dense), IQuest, EXAONE 3/4, SmolLM3, Seed-OSS, Arcee, ERNIE 4.5, Hunyuan dense, Jais 2, CWM, HyperCLOVAX, NanoChat, Apertus, Persimmon, MiniCPM 1/2 | safetensors, GGUF | D | D | D | D | D | T 4e-5 .. 1.6e-3 (one fixture each); Persimmon direct safetensors by token id 7.2e-6 (scaled tiny fixture, see the llama.cpp-converter table) |
| Llama 4 (`llama4`, chunked attention, NoPE layers) | safetensors, GGUF | D | D | D | D | D | T 1.6e-4 |
| gpt-oss (`gpt_oss`, sinks, clamped SwiGLU) | safetensors (MXFP4), GGUF | D | D | D | D | D | T 1.2e-4 |
| Qwen2-MoE, Qwen3-MoE, Mellum (`qwen2_moe`, `qwen3_moe`, `mellum`) | safetensors, GGUF | D | D | D | D | D | T 1.3e-4 / 2.0e-4 / 1.9e-4 |
| GLM-4.5/4.6/4.7 (`glm4_moe`), GLM-4.x-Flash (`glm4_moe_lite`), dots.llm1, ERNIE 4.5 MoE, Hunyuan MoE/Hy3, MiniMax-M2, EXAONE-MoE, AFMoE/Trinity, Solar-Open, Sarvam-MoE, GraniteMoE (+shared, SWA) | safetensors, GGUF | D | D | D | D | D | T 1.1e-4 .. 2.7e-4 |
| Step-3.5-Flash / Step-3.7-Flash text (`step3p5`) | safetensors (Hub layout); llama.cpp `step35` GGUFs are refused (clamped SwiGLU, scaled partial rotary factors) | D | D (per-head gate) | D | D | H (attention layers: per-head gate) | T 6.0e-4 (new; the real 196B checkpoint was not run). The clamped SwiGLU of the last layers (`swiglu_limits`) is not implemented |
| Kolibri-1, Bienenelfe-1 (`kolibri1`) | safetensors | D | D | D | D | D | T (tiny fixture against `kolibri1.py` math, SWA 4:1 + NoPE, sandwich norms, sigmoid MoE without score renorm, shared expert; 0 host layers on CPU backend, logit diff 2.9e-6) |
| Ergo (`ergo`, Amazon-FMR/Ergo) | safetensors | H | H | H | H | H | T (tiny fixture against `modular_ergo.py` prefill & decode: 2-matrix ReLU², fused QKV, `global_attention_scale`, `ErgoResidualGate`, 3D transposed experts, `post_expert_norm`, `shared_experts.norm`) |
| MiMo-V2-Flash (`mimo_v2_flash`: per-layer KV heads, sinks, value scale) | safetensors, llama.cpp `mimo2` GGUF (alias) | D | D (value scale) | D | H on AMD GPUs (attention layers stay on the host: the HIP decode step differs, see device runs) | H (attention layers: value scale) | T 2.7e-4 (new fixture; the real 309B checkpoint was not run); the `mimo2` header of a real file was checked against the metadata keys, no such file was run |
| DeepSeek V2/V3/R1, Kimi K2, Mistral Large 3 / Mistral 4, Youtu (`youtu`, `youtu_llm`), Sarvam-MLA, MiniCPM3, Ling-2 (`deepseek_v2`, `deepseek_v3`, `kimi_k2`, `mistral4`, ...) | safetensors (also FP8 block), GGUF `deepseek2` | D | D | D (equal KV head count) / H | D | D | T 1.4e-4 .. 2.0e-4 |
| DeepSeek-V3.2, GLM-5 / GLM-5.x (`deepseek_v32`, `glm_moe_dsa`; GGUF `deepseek32`, `glm-dsa` by name) | safetensors | D | D | D / H | D | D | T 2.3e-4 / 1.8e-4 with `index_topk` above the sequence length; **T 1.7e-4 / 3.5e-4 with the indexer cutting 4 of 12 tokens** (`deepseek_v32_sparse`, `glm_moe_dsa_sparse`). The exact lightning-indexer selection runs on the CPU path and, since 2026-10-30, on CUDA, HIP and Vulkan devices (see "Sparse-attention indexer" below); the other backends attend densely (exact up to `index_topk` tokens) unless `FLLM_DSA=exact` puts the layers on the host |
| DeepSeek-V4 / V4.1 (`deepseek_v4`; GGUF `deepseek4`) | safetensors (transformers and Hub tensor names; bf16/f16/f32) | D | D | D | D | C | T 5e-7 .. 1e-6 (new; 12..40 positions, also cached decoding and server completions). CUDA, HIP and Vulkan run the whole model (hyper-connections, compressors, sliding-window and compressed attention with the indexer, per-sequence device state; the routers and hash tables of the MoE layers are evaluated on the host); Metal runs it on the CPU with a notice; no MTP head; FP8/FP4 Hub weights not read; the real checkpoints were not run |
| MiniMax-M3 text (`minimax_m3_vl_text`; GGUF `minimax3`) | safetensors (vision tower not imported) | D | C | C | C | C | T 7e-7 .. 1.5e-6 (new; 12..40 positions, cached decoding, server completions; the block selection matters: dense attention is off by 0.40). The block indexer, the block-sparse attention, the sigmoid-routed experts and the dense layers run on CUDA, HIP and Vulkan (`Stream::block_select`, `Stream::block_attention`); other backends run the model on the CPU with a notice; the real 428B checkpoint was not run |
| Inkling text (`inkling_text`; GGUF `inkling`) | safetensors (vision, audio and MTP tensors not imported) | D | C | C | C | C | T 1.7e-7 .. 1.8e-7 (new; 12..40 positions, cached decoding, server completions; sliding window, distance clamp, log scaling, shared experts exercised). The convolutions (`conv_resid`), the relative-position attention (`rel_attention`) and the experts run on CUDA, HIP and Vulkan (routing on the host); other backends run the model on the CPU with a notice; the real 975B checkpoint was not run |
| LongCat-Flash (`longcat_flash`; GGUF `longcat-flash`) | safetensors | D | H | H | H | C | T 1.4e-4 .. 1.7e-4 (new; 12..40 positions, cached decoding, server completions; zero experts and the cross-layer shortcut exercised). The whole model runs on CUDA, HIP and Vulkan: the shortcut experts use the device routing on CUDA (`moe_zero_fold` for the zero experts) and host routing with device experts on HIP and Vulkan; the real 560B checkpoint was not run |
| GLM-5-Next / GLM-5.3-Flash text (`glm5_next`; GGUF `kimi-linear` + hyper-connections) | safetensors (vision tower skipped) | D | D | D | D | C | T 8.7e-5 .. 9.2e-5 (new; 12..40 positions, cached decoding, server completions; the k-pool indexer cuts the context to 2 pools + tail). Runs completely on CUDA, HIP and Vulkan: Sinkhorn hyper-connections, Kimi delta layers, latent attention without rotary values, the k-pool indexer and the clamped feed-forward are device operations (see "Models added with their own decoders"); the real 320B checkpoint was not run |
| Ling-3.0 (`bailing_hybrid`: Kimi delta layers with direct bounded gates + rotary latent attention with a head gate + MoE; GGUF `kimi-linear`) | safetensors (Hub `attention.*` and transformers 5 names) | D | D | D | D | H | T 3.9e-5 .. 4.7e-5 (new; 12..40 positions, cached decoding, server completions). The Kimi delta layers and the latent attention layer (its output gate is the per-head gate operation of the standard layers) run on the device (CUDA, HIP, Vulkan). Each was compared with the CPU on the tiny model while the other still ran on the host: the same 16-token text on `cuda:0`, `vulkan:1`, `vulkan` and `hip:0` for the delta layers, on Vulkan (Radeon 840M) and HIP for the latent attention; the real checkpoint was not run |
| NemoChonk-Nano-95B-A7B (`nemochonk`: GDP gated-delta-product layers, sparse multi-query attention with a lightning indexer, static wide-residual hyper-connections, shortcut latent MoE or dense squared-ReLU FFN; GGUF `nemochonk`) | safetensors (Mistral-native `params.json`), GGUF `nemochonk` | D | H (runs on the CPU with a notice) | H | H | H | R: greedy continuations identical to llama.cpp token for token on a real-shaped random model (2 blocks, production shapes, FP32) and on an 8-block slice of the real MXFP4 file (M-, ME and *E blocks). Converted tensors match llama.cpp's converter on the random model (same names, shapes and values; the two expert stacks differ only by storage type, F32 here vs MXFP4 there). Tiny CI fixture `testdata/nemochonk_tiny` against a recorded llama.cpp continuation: same argmax at all 10 steps, log-probabilities within 0.034. On a second F32 tiny (2 blocks), switching each part off in both engines (GDP, MQA with indexer, routed experts, shared expert, hyper-connection writes, the dense FFN of the GDP block) leaves the sorted top-5 log-probabilities equal within 6e-7 at prompt lengths 1, 2, 4, 12, 40 and 64. Speed on the real MXFP4 slice (alternating medians of 5 pairs, prompt 512 / decode 64, AVX2 in both engines on an EPYC machine, llama.cpp built natively from the same source): prompt 47 vs 42 tok/s (1 thread), 171 vs 141 (4) and 315 vs 266 (8); decode 19.0 vs 16.9, 58 vs 50 and 72 vs 68. The attention layers use the tiled attention kernels, also over the positions the indexer chooses beyond 2048 tokens (greedy text equal to llama.cpp's at 300 and 2600 prompt tokens). Vision tower and MTP head are not converted (the converter says so). |
| Ling-3.2 Air/Flash (`bailingmoe3` in llama.cpp GGUFs; Kimi delta layers with direct bounded gates + rotary latent attention; fLLM's own conversion writes `bailingmoe3` GGUFs) | safetensors (Hub `attention.*` and transformers 5 names), GGUF `bailingmoe3` | D | D | D | D | H | T 3.2e-5 on tiny fixtures against the author's model code (Flash/VL/Air). Our converter's tiny-model output matches llama.cpp's converter tensor for tensor (124/124 byte-identical, decay-rate sign included), and both engines run our file with the same greedy continuation and top-5 log-probabilities. On real weights (12-block IQ2_XXS slice) the engines agree on 12 of 12 greedy steps (worst top-5 log-probability difference 0.5); on a 700-token prompt they agree on 9 of 12 (worst 0.7). With the late blocks isolated one at a time and dequantized to F16, both engines differ from llama.cpp by 0.001–0.006 on 23 of 24 prompts, and on the IQ2 file each engine is off from the F16 result of the same weights by the same amount (means 0.06–0.13), so both round equally much; the one remaining F16 case is a router tie (last-slot margin about 3e-4 against a logit rounding difference of 2e-3; the F32 slice of the same weights agrees to 0.002). Speed on the real slice (alternating medians of 5 pairs, prompt 512 / decode 64, AVX2 in both engines on an EPYC machine, llama.cpp built natively from the same source): prompt 72 vs 68 tok/s (1 thread), 259 vs 244 (4) and 480 vs 470 (8); decode 20.8 vs 20.3, 63 vs 60 and 94 vs 93. The quantized kernels of both engines are equally far from the same model with unrounded activations (first-token log-probabilities, 12 prompts of 8 to 60 tokens: 0.12 on average for either). MTP tensors are dropped at conversion, as before |
| Hy4 (`hy_v4`; GGUF `hy4`) | safetensors (transformers and Hub names) | D | D | D | D | C | T 1.4e-4 .. 1.7e-4 (new; indexer cutting 4 keys, 12..40 positions, cached decoding, server completions). CUDA, HIP and Vulkan run the hyper-connections (`hc_mix`, `hc_combine`), the latent attention with its sigmoid output gate and sinks, and the tail-rotated lightning indexer with the sparse attention on the device; the clamped SwiGLU feed-forward runs through `glu_clamped`. Layer streams against the CPU on Vulkan (Radeon 840M): 0.0001 relative at every layer. See "Models added with their own decoders" for the text comparison. The real checkpoint was not run |
| Hy4 (`hy_v4`; GGUF `hy4`) | safetensors (transformers and Hub names) | D | D | D | D | C | T 1.4e-4 .. 1.7e-4 (new; indexer cutting 4 keys, 12..40 positions, cached decoding, server completions). Accelerators run on the CPU with a notice; the real checkpoint was not run |
| Laguna (`laguna`, per-head attention gate) | safetensors | D | H (attention layers) | H | H | H | T 2.6e-4 |
| DeepSeek-V3.2, GLM-5 / GLM-5.x (`deepseek_v32`, `glm_moe_dsa`) | safetensors | D | D | D / H | D | D | T 2.3e-4 / 1.8e-4 (new). The sparse-attention indexer runs on the CPU and on CUDA, HIP and Vulkan devices; other backends attend densely, which equals DSA while the context is at most `index_topk` (2048) and is approximate beyond |
| Laguna (`laguna`, per-head attention gate) | safetensors | D | D | D | D | H (attention layers) | T 2.6e-4 |
| K2 Horizon, G9v3 (`k2_horizon`, `g9v3`) | safetensors, GGUF | D | D | D | D | D | T 1.5e-4 .. 1.9e-4 (remote-code reference) |
| Qwen3-Next, Qwen3.5/3.6/3.8, MoE (`qwen3_next`, `qwen3_5`, `qwen3_5_moe`; GGUF `qwen35`, `qwen35moe`) | safetensors, GGUF | D | D | D | D | D | T 1.2e-4 .. 3.0e-4; T+G for the Qwen3.5/3.8 GGUFs |
| Kimi-Linear 48B-A3B (`kimi_linear`: KDA + latent attention without rope + MoE) | safetensors | D | D | D | D | D | T 8.2e-5 (new fixture; the KDA recurrence is also checked against `fla.ops.kda.naive` in `rust/engine/testdata`) |
| RWKV-7, RWKV-6 (`rwkv7`, `rwkv6`; GGUF `rwkv7`, `rwkv6`) | safetensors (fla layout / HF RWKV-6), GGUF | D | D | D | D | C | T 4.4e-6 (RWKV-6) / 1.8e-5 (RWKV-7) by token id against `scripts/rwkv_reference.py` on the tiny checkpoints (transformers has no RWKV-6/7; the authors' `rwkv` package in full F32 gives the same first-token rows on the real 0.1B files); llama.cpp files 7.9e-6 / 8.3e-6 (committed tests `rust/engine/tests/recurrent_families.rs` and `rust/engine/tests/llama_cpp_fixtures.rs`). Original BlinkDL `.pth` files (no config.json, authors tensor names) load directly for both generations, configuration derived from the tensors. QRWKV (`rwkv6qwen2`, RWKV-6 time mixing with Qwen2 channel layers and GQA widths) runs on the host path: tiny direct check 2.1e-7 against the authors' modeling code with the GLA recurrence unrolled. R: real 0.1B RWKV-7 and 1.6B RWKV-6, see below |
| Mamba 1/2, Falcon-Mamba (`mamba`, `mamba2`, `falcon_mamba`) | safetensors, GGUF | D | D | D | D | H | T 3e-7 .. 6e-7 |
| Granite 4 hybrid, Bamba, Nemotron-H and Nemotron-3 (`granitemoehybrid`, `bamba`, `nemotron_h`, latent MoE) | safetensors, GGUF | D | D | D / H | D / H | H | T 3e-5 .. 1.6e-4; T+G for Nemotron-3-Nano |
| Falcon-H1, Zamba2 | safetensors | D | D | D | D | H | T 1.8e-4 / 1.6e-3 by the older relative measure; Zamba2 direct safetensors 1.2e-7 by token id on the tiny fixture (committed test); the real Zamba2-1.2B German text matches an F32 transformers reference to 5e-5 over the full divergence row (see below). Falcon-H1 (Mamba-2 branch next to the attention, any order of gate and norm) is D on CUDA, HIP and Vulkan; Zamba2 (shared transformer block with per-call adapters in front of the Mamba-2 mixer) runs on the device too: the block (concatenation with the embeddings, norm, attention with the model's KV cache, GELU-gated MLP, per-call linear layer) is a device path of its own |
| Jamba (`jamba`) | safetensors | D | D | D | D | H | T 1.2e-4 (the learned dt/B/C norms run on the device since this change) |
| LFM2, LFM2-MoE | safetensors | D | D (dense) / C (MoE) | D (dense) | D (dense) | H | T 1.8e-4 / 2.9e-4 |
| JetMoE (`jetmoe`, experts in the attention too) | safetensors | D | C | C | C | C | T 1.2e-7 (tiny fixture; permanent direct-load test `hybrid7_families_load_directly_and_match_transformers_logits`; only the CPU path was run here). Real checkpoints: `jetmoe/jetmoe-8b-mic` agrees with transformers to 1.3e-7 over the whole vocabulary (its layer norms take the `JetMoeRMSNorm` class-default epsilon 1e-6 in transformers, its final norm the config value; the engine now mirrors that split), and the first two layers of `jetmoe/jetmoe-8b` agree to 0.034 plain / 6.1e-5 with F32-expanded weights. Full 8B checkpoints were not run end to end here |
| FlexOlmo (`flex_olmo`) | safetensors | D | C | C | C | C | T 1.8e-6 (tiny fixture; permanent direct-load test as above; only the CPU path was run here). No real checkpoint was run: the released FlexOlmo penta/7x7B files are several gigabytes each, so for this family only the tiny fixture proves the maths |
| Doge (`doge`) | safetensors | D | H | D | H | H | T 2.7e-7 (tiny fixture; permanent direct-load test as above). Real checkpoints: Doge-60M/160M match the authors' code in F32 to 4.7e-5 over the whole vocabulary with F32-expanded weights (the Hub's Doge-320M is byte-identical to Doge-60M); Doge-20M matches transformers' Doge class to 9.5e-6; Doge-20M-MoE, Doge-20M-MoE-checkpoint and Doge-120M-MoE match the per-token routing of transformers' DogeCDMoE (gather over the product-key grid) to at most 6.2e-5. CUDA/HIP kernels exist in source (per-query-head decays) but were changed without a compile or run here; see the card plan below. Metal has no Doge device path (host fallback). |
| LFM2-MoE (`lfm2_moe`; GGUF `lfm2moe`) | safetensors, GGUF | D | C | C | C | C | T 1.1e-6 .. 1.8e-6 direct and converted; T+G 2.3e-6 on llama.cpp's file (permanent fixture). Missing-key defaults now match llama.cpp's LFM graph (`norm_w=true`) and the configuration class. Real checkpoint: the first four layers of `LiquidAI/LFM2.5-8B-A1B` agree with transformers to 0.056 plain / 1.2e-4 with F32-expanded weights (arg-max equal on five prompts; on the worst prompt the largest logit is 7.21, so the difference is 1.7e-5 of it; every layer output matches to at most 1.8e-5, the residual is F32 summation-order accumulation through the four layers and the head). Only the CPU path was run here |
| Nemotron-H MoE (`nemotron_h`, `nemotron_h_moe`; GGUF `nemotron_h`, `nemotron_h_moe`) | safetensors, GGUF | D | C | C | C | C | T 1.7e-6 direct; T+G 1.8e-6 on llama.cpp's file (permanent fixture). Missing-key default now matches llama.cpp's sigmoid gating. Dense `nemotron_h` blocks use the released tensor names (`backbone.layers.*.mixer.*`, `mlp.*`). Real checkpoints: the first layer of `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` agrees with transformers to 0.018 plain / 2.9e-5 with F32-expanded weights (the dt clamp follows `time_step_limit`, not the init-only `time_step_min`/`max`); the FP8 and NVFP4 files of the same model load through their ModelOpt `hf_quant_config.json`; against a reference that dequantizes the weights by the published rule they agree to 0.018 / 0.023 (arg-max equal on five prompts each), and on hand-dequantized F32 files the engine agrees with that reference to 3.5e-5, so the activation path is F32. Tensor check: the engine's NVFP4 dequantization is bit-identical to the hand dequantization; its FP8 scales ride in the packed format as F16 (`PackedData::Fp8Marlin` in `packed_quant.rs`), which rounds the per-tensor scales (relative error 1.6e-4 / 2.3e-4 on this layer) and accounts for the remaining FP8 difference. Only the CPU path was run here |
| Jamba (`jamba`) | safetensors, GGUF | D | C | C | C | C | T 1.7e-6 direct; T+G 1.5e-6 on llama.cpp's file. Missing `ssm.dt_b_c_rms_eps` on llama.cpp files now falls back to the model RMS eps, as llama.cpp's graph does. Real checkpoints: `ai21labs/Jamba-tiny-dev` to 0.046 plain / 2.4e-5 with F32-expanded weights, and the first six layers of `ai21labs/AI21-Jamba-Reasoning-3B` to 0.042 plain / 4.7e-5 expanded (arg-max equal on five prompts). Only the CPU path was run here |
| OLMo hybrid (`olmo_hybrid`) | safetensors | D | C | C | C | C | T 2.6e-6 (tiny fixture; permanent direct-load test as above; only the CPU path was run here). Real checkpoints: the first four layers of `allenai/Olmo-Hybrid-7B` agree with transformers to 0.020 plain / 3.3e-5 with F32-expanded weights (the released checkpoints rotate nothing: they set `rope_theta` to None and transformers builds no rotary embedding then), and the first two layers of `allenai/BAR-2x7B-Base` to 0.020 plain / 7.3e-5 expanded (arg-max equal on five prompts) |
| DBRX | safetensors | D | C | C | C | C | T 1.3e-4 |
| Grok-1, Step-3 (not 3.5), PLaMo, TeleChat, Param2, A.X, Hy4, GigaChat3.5, Pangu, HRM-Text | - | - | - | - | - | - | N (config name recognised, no decoder: the converter or the loader refuses with the reason) |
| DeepSeek-V4, Inkling, Motif, Kimi K3, GLM-5-Next, Ling-3.0, MiniMax-M3, LongCat-Flash, MiniMax-M1 | - | - | - | - | - | - | N (see Open gaps) |
| Kimi K3 (`kimi_k3`: Kimi delta layers with full-rank gates, rotary-free latent attention with an output gate, SiTU latent MoE, block attention residuals (device kernel `attn_res_mix` for Vulkan and CUDA, selftest against the host formula; on the device by default, `FLLM_ATTN_RES_HOST=1` keeps it on the host; tiny random checkpoint: the host pass matches the model's own code (relative error 2.7e-5), the device pass gives identical greedy generation for the f32 checkpoint on lavapipe and on a Tesla T4 (attention and residual mixing on the device, the latent experts on the host), with Q8_0 weights the generation of the random model diverges after a token or two, but so does the CPU's own Q8_0 against its f32 run (first differing characters 9, 0, 3, 1), so that is the quantisation noise of a model with tiny logit gaps and not a kernel difference; the same holds on a Tesla T4 with every layer on the device (`FLLM_LATENT=device`, first differing characters 1, 2, 0, 1 against the CPU's Q8_0)); GGUF `kimi-linear`) | safetensors (bf16 / f32; the Hub MXFP4 weights are not read) | D | H | H | H | H | T 2.9e-5 on a tiny fixture of its latent attention layers, compared with the model repository's own `modeling_kimi_linear.py` (24 positions, f32 KV cache; see `scripts/verify_kimi_k3.py`). The delta layers of K3 were not run against their reference (it needs `fla`); they share the code verified by the Kimi-Linear, Ling-3.0 and GLM-5-Next fixtures. The real 2.8T checkpoint was not run |
| Qwen3.8-Flash-Next (`qwen4_exp`: Qwen3.5 delta / gated attention layers + MoE in gated residual streams, hashed n-gram embeddings (PLE), token indexer; GGUF `qwen3next` with extra metadata, or llama.cpp's `qwen4exp` GGUF: tiny model agrees with llama.cpp to 1.8e-4, see architectures.md) | safetensors (text part; n-gram table as one tensor or `shard_N`) | D | D | D | D | C | T 2.0e-6 .. 5.1e-6 with a float32 KV cache and 2.2e-4 .. 2.5e-4 with the default half-precision cache (12, 20, 33, 40 positions, cached decoding too; the dense indexer is 0.34 off). Greedy server completions identical (4 concurrent requests); Runs completely on CUDA, HIP and Vulkan devices (streams, n-gram embeddings, token indexer; see "Models added with their own decoders"); delta heads must be 64 or 128 wide on CUDA / HIP (32 to 128 on Vulkan), so the key-width-8 fixture stays on the host and `qwen4_exp_wide` is the device fixture. The real 180B checkpoint was not run |
| Motif, MiniMax-M1 | - | - | - | - | - | - | N (see Open gaps) |

## Encoders, rerankers, embedders

All use the `bert` GGUF architecture family and the Rust encoder (`encoder.rs`); no generation. Reference scripts are
`scripts/encoder_verify/*.py` (each converts a tiny random model, serves it and compares with transformers /
sentence-transformers). Encoders run on the CPU; the GPU is used only through the helper path (`helper_model_uses_gpu`).

| Family | Formats | Verified (run of 2026-10-30 on the build host) |
| --- | --- | --- |
| BERT, RoBERTa, XLM-R, DistilBERT, ELECTRA (embedding, cross-encoder rerank, classifier) | safetensors, GGUF | T: rerank and score within 2e-7, RoBERTa mean cosine 1.0 |
| ModernBERT (`modernbert`) | safetensors | T: cosine 0.99999997, max error 1.4e-4 .. 3.5e-4 of the reference range |
| NomicBERT / nomic-embed | safetensors | T (earlier run, also the real nomic-embed-text-v1.5) |
| BGE-M3 dense / sparse / multi-vector, ColBERT v2, SPLADE-style MLM heads | safetensors | T: dense cosine 1.0, ColBERT rows 1.0, sparse entries equal, scores within 2e-6 |
| GTE-new (`new`), Jina-XLM-R | safetensors | verification scripts need third-party remote code (`GTE_REMOTE_CODE_DIR`, `JINA_REMOTE_CODE_DIR`); not run in this audit |
| Qwen3-Embedding / Qwen3-Reranker, LlamaBidirectional, EmbeddingGemma (bidirectional Gemma-3 + Dense modules), reward models (Qwen2/Qwen3 sequence classification) | safetensors | T: cosine 1.0, rerank score within 1e-7 |
| sentence-transformers pipelines (pooling modes, Dense, Normalize, dimensions) | safetensors | T: cosine 1.0 (`verify_st_pipeline.py`) |

## Vision, audio, speech

| Part | State |
| --- | --- |
| Vision towers: Qwen2-VL, Qwen2.5-VL, Qwen3-VL | implemented in Rust, T against transformers ([vision-audio.md](vision-audio.md)) |
| SmolVLM / Idefics3 through a llama.cpp `mmproj` file | implemented, unit tests only |
| Gemma 3/4, Llama 4, Mistral 3, GLM-4V, InternVL, Pixtral, Step-3.7 and other vision towers | not imported: the text model converts, image input is not available (the tower tensors are skipped) |
| Speech recognition | Qwen3-ASR (see [vision-audio.md](vision-audio.md)); Whisper, Parakeet, speech output and audio language models are not implemented in the engine |
| MTP / NextN heads | read for a few families (`nextn.*`), dropped for MiMo and Step-3.5 |

## Quantization and checkpoint formats

| Format | Read natively | Notes / verified |
| --- | --- | --- |
| GGUF F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 | yes, native kernels | the writer is byte-identical to `llama-quantize` for the classic types |
| GGUF Q2_K..Q6_K (K-quants), IQ1..IQ4 (I-quants), TQ1_0/TQ2_0, MXFP4, NVFP4, Q1_0/Q2_0, Prism PQ2_0/PTQ1_0/PQ1_0 | yes (38 types, `fllm-rs formats`) | native kernels for Q4_0..Q8_0 and Q4_K/Q5_K/Q6_K; the other types are decoded (expanded to F16/F32 at upload on GPUs) |
| safetensors F32/F16/BF16, sharded; PyTorch `.bin`/`.pt` | yes | direct loading without writing a GGUF file |
| GPTQ 2/3/4/8-bit, `gptq_v2`, `g_idx`, sym/asym | yes | checked against gptqmodel fixtures |
| AWQ 4-bit GEMM, asymmetric and symmetric (`zero_point: false`) | yes | symmetric added 2026-10-30; the layout of a real AutoRound-AWQ repository was checked from its tensor headers (qzeros all 8) |
| Intel AutoRound (`quant_method: auto-round`, `auto_round:auto_gptq`, `auto_round:auto_awq`) | yes (new) | read as GPTQ / AWQ; tensor names, shapes and the zero-point convention (stored minus one) were checked on the headers of real exports; no AutoRound checkpoint was run end to end. Other packings: refused with the reason |
| FP8 (per tensor, block-wise), `fbgemm_fp8`, ModelOpt FP8 | yes | stays FP8 on devices that have kernels |
| NVFP4 (ModelOpt, compressed-tensors), MXFP4 (gpt-oss, compressed-tensors) | yes | |
| bitsandbytes NF4/FP4 (double quant), LLM.int8 | yes | checked against bitsandbytes fixtures |
| MLX affine (2-8 bit, any group size) | yes | |
| MLX `mxfp4`, `nvfp4`, `mxfp8` modes | yes (new), expanded to F16 | decoded values equal `mx.dequantize` on tiny matrices (`scripts/make_mlx_fp_fixtures.py`, mlx 0.32.4 CPU); no real MLX fp-mode repository was run |
| EXL2, EXL3 | yes | [exl-formats.md](exl-formats.md) |
| compressed-tensors int4/int8 symmetric (pack-quantized, int-quantized) | yes | native `Q4Z` / `Q8_0` |
| compressed-tensors integer weights with zero points (asymmetric) or `weight_g_idx` (activation order), 1-8 bits | yes (new), expanded to F16 | zero points: decoded values equal the compressed-tensors 0.20.1 library's own decompression (4 and 8 bits, group and channel strategies, `scripts/make_ct_int_fixtures.py`). **Activation order is covered only by a hand-made unit test** of the group-per-column rule: compressed-tensors 0.20.1 no longer writes `weight_g_idx`, so no library reference exists, and no real act-order repository was run |
| GPTQ-Marlin / IST-DASLab Marlin repacked checkpoints (`checkpoint_format: marlin`; tensors `B`/`s` or `qweight`/`scales`), symmetric 4 and 8 bits | yes (new), read back to plain values and expanded to F16 | the inverse of vLLM's tile and scale permutation, checked against that permutation code on tiny matrices (`scripts/make_marlin_fixtures.py`) and on a real 4-bit TinyLlama Marlin repository (`B`/`s` layout, group 128): the converted model (CPU, f16) writes coherent, correct text on four prompts (Paris, counting, `fibonacci(n-1) + fibonacci(n-2)`, 100 degrees C); none of the four greedy texts is identical to the unquantized model's, they share 5 to 35 leading characters (4-bit quantization, not checked further); a wrong tile permutation would produce noise. `desc_act` and zero-point (`sym: false`) Marlin checkpoints are refused |
| AQLM (`quant_method: aqlm`, codes + codebooks + scales) | yes (new), expanded to F16 | decoded values equal `aqlm.utils._dequantize_weight` on tiny layers (8-bit codes in 2 codebooks; 12-bit codes with output groups, `scripts/make_aqlm_fixtures.py`); the tensor names, dtypes and shapes were checked on the header of a real 2-bit Llama-2 repository (`scripts/st_peek.py`, I16 codes `[4096, 512, 1]`, 1 x 16-bit codebooks); that 2.4 GB repository was not converted or run |
| Hugging Face BitNet packed ternary (`quant_method: bitnet`) | yes (new) | T 2.4e-4 (`scripts/verify_bitnet_packed.py`, packed with transformers' own `pack_weights`); the tensor layout also matches the headers of microsoft/bitnet-b1.58-2B-4T. The reference BitLinear rounds activations to 8 bits per token; fLLM does not |
| HQQ, torchao, Quark, EETQ, QuIP#, SpQR, VPTQ, HIGGS, fp_quant, BitBLAS / IPEX repacks | no | the converter names the method, the reason and the way out (re-export as GPTQ/AWQ/compressed-tensors, or use the original weights). Header checks of real repositories: HQQ repositories ship pickled `qmodel.pt` files (Python `meta` dicts); a torchao "HQQ" export (`SocialLocalMobile/Qwen3.5-35B-A3B-HQQ-INT4`) stores `Int4TilePackedTo4dTensor` inner tensors (`__qdata` I32 `[n/8, k/128, 32, 4]`, `__scale_and_zero`) in the device-specific tinygemm tile layout under ExecuTorch tensor names; EETQ and the rotation-based methods (QuIP#, HIGGS, fp_quant) cannot be expanded layer by layer. Not decoded: no reference could be built in the time available, and guessing a layout would give wrong weights |

## Real checkpoints run in this audit

CPU only, on the shared build host, small models only (the downloads were deleted afterwards). `scripts/verify_real_model.py` compares
greedy continuations of four short prompts (24 tokens, f16 KV cache, so near ties can flip) with transformers in float32;
logits were compared with `verify_checkpoint` (f32 KV cache) where noted.

| Model | What it exercises | Result |
| --- | --- | --- |
| microsoft/bitnet-b1.58-2B-4T (packed uint8 ternary weights) | `quant_method: bitnet` reader, `bitnet` architecture with sub-norms, tied embeddings | logits of 19 positions against transformers on the unpacked weights (`scripts/unpack_bitnet.py`): relative 1.7e-4, arg-max equal everywhere. Greedy text: the first audit saw divergences after 4 to 38 characters and blamed the f16 KV cache. **That was a prompt bug, not numerics:** the converter ignored the BOS template of `tokenizer.json`, so fLLM prompted the model without BOS. With the fix, four of four continuations are identical to transformers with the f16 and with the f32 KV cache (`scripts/verify_kv_numerics.py`). The reference BitLinear's 8-bit activation rounding is applied by neither side |
| microsoft/bitnet-b1.58-2B-4T-gguf (`ggml-model-i2_s.gguf`, architecture `bitnet-b1.58`, 1.19 GB, I2_S tensors) | the BitNet fork's GGUF layout, I2_S decoding (kept as exact Q8_0 blocks), neox rotary pairs | logits of 16 positions against transformers on the unpacked bf16 weights: relative 5.2e-3 (max abs 0.23 on a span of 45), arg-max equal everywhere. The difference is larger than for the safetensors path because the file keeps the f32 weight scale while the reference rounds it to bf16 (not isolated further). Greedy text: three of four continuations identical to transformers, the fourth differs after 48 characters (`is_prime(num)` against `is_prime(n)`). The decoded weights of four tensors of layer 0 agree with the unpacked reference up to that scale rounding (0.15 %), so the block layout is right |
| kyutai/helium-1-2b | The Hub config of this model is plain `llama`, so it runs through the Llama path (the new `helium` model type is for transformers-native Helium configs only) | logits of 18 positions: relative 5.4e-4, arg-max equal. Greedy text: the first audit saw two of four prompts diverge. Cause: `config.json` names BOS id 0 while the tokenizer template puts `<s>` (id 1) in front; fLLM used 0. Fixed (the template wins over the configuration): four of four identical to transformers with the f16 and the f32 KV cache |
| kyutai/helium-1-preview-2b (4.35 GB BF16, full model) | The most used Helium safetensors file; declares `helium` with rope theta 100000 (the `kyutai/helium-1-2b` config declares `llama`) | Direct load and converted F32: greedy continuation of 32 tokens identical token for token; converted F32 full row 3.9e-5 against transformers (direct BF16 3.0e-2, the packed-BF16 activation rounding, measured again with the F32 file); tokenizer ids equal transformers on 5 of 5 texts |
| baichuan-inc/Baichuan2-7B-Chat and Baichuan2-13B-Chat (first 2 layers by full-file slice, real configs) | The released 7B (rotary, NormHead) and 13B (ALiBi, NormHead) shapes on real weights; the range slicer first wrote corrupt tensors (9 of 17 non-finite), re-sliced from the full files with every tensor finite | Converted F32 full rows 1.4e-5 (7B) and 2.1e-5 (13B) against the authors' modeling code; greedy 32/32 identical both; tokenizer ids equal on 5 of 5 texts both (direct BF16 rows 1.5e-2 / 5.1e-3, packed-BF16 rounding) |
| Nekochu/nanochat-d24 (first 2 layers by range slice, the authors' gpt.py variant) | The newer nanochat variant on real weights: resid/x0 lambdas (24-entry vectors taken at the layer count), smear and backout scalars, value embedding on layer 1, window pattern SSSL | Direct load: full row 5.8e-5 against the authors' GPT; greedy 32/32 identical; tokenizer ids equal on 5 of 5 texts. (The first slice was written with the header-length offset fault — every tensor shifted — and has been replaced; the synthetic tiny that drove the variant implementation upstream of it is independent of the slice) |
| naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B (0.57 GB) | The released config declares plain `llama` with no HyperCLOVAX multiplier fields, so it runs through the Llama path; the `hyperclovax` type (MuP multipliers, `use_post_norm`) covers transformers-native configs | Direct load (no conversion) against transformers (bf16): greedy continuation of 40 tokens identical token for token. Tokenizer: ids equal on 2 of 5 texts against the transformers wrapper, and on all 5 against the checkpoint's own `tokenizer.json` read by the `tokenizers` library — the transformers GPT-2 wrapper rebuilds the pre-tokenizer and ignores the file's split pattern, while fLLM follows the file |
| naver-hyperclovax/HyperCLOVAX-SEED-Think-14B (first 2 layers by range slice, real config: embedding_multiplier 10, logits_scaling 0.125, attention_multiplier 0.0078125, use_post_norm true) | The `hyperclovax` type on real weights: MuP multipliers and peri-layer post norms, GQA 48/8 | Converted F32 full row 3.8e-5 against transformers; greedy 32/32 identical ("104909, 101226, 101369, …" decoded); tokenizer ids equal on 5 of 5 texts |
| OpenKing/vualtgemma-1b-non-gated (first 2 layers by range slice) | An open copy of `google/vaultgemma-1b` (2.08 GB, BF16); ties the head (the released config omits `tie_word_embeddings`), query_pre_attn_scalar 256 | Converted F32 full row 3.4e-5 against transformers; greedy 32/32 identical (the 2-layer slice only emits the period token, as the mic variant does); tokenizer ids equal on 5 of 5 texts |
| mistralai/Ministral-8B-Instruct-2410 (first 2 layers by range slice: full + sliding) | The released config declares `mistral` with `layer_types`; runs through the ministral plan | Converted F32 full row 1.3e-4 against transformers; greedy 32/32 identical; tokenizer ids equal on 5 of 5 texts |
| hf-tiny-v2/tiny-random-CwmForCausalLM (full tiny checkpoint) | The released-shape tiny CWM (gelu activation named by its config) | Direct load full row 1.5e-7 against transformers; greedy 32/32 identical. The repo ships no tokenizer files; ids compared through a Llama-3 tokenizer of the same vocabulary |
| nanochat-students/nanochat-d20 (1.12 GB BF16) and dnakov/nanochat-d20 (2.08 GB, GPT-2 tensor names renamed in Python for the reference) | The released nanochat checkpoints: transformers-layout and GPT-2-layout files of the same architecture; both carry the logit soft cap 15.0 (students spells it `logits_soft_cap`, dnakov omits it) | Direct load: tokenizer ids equal on 5 of 5 texts both; greedy 32/32 identical both. Full rows: students converted F32 7.6e-5, dnakov direct 6.1e-5 (students direct BF16-packed 7.4e-2: the packed-BF16 compute rounds activations, measured again with the F32 file per the bf16 rule) |
| RWKV/RWKV7-Goose-World2.8-0.1B-HF (RWKV-7, 0.1B) and BlinkDL/rwkv7-g1d-0.1b `.pth` | direct safetensors load; direct `.pth` load (original layout) | 32-token greedy texts from the direct server: the `.pth` file matches the authors' `rwkv` package (cpu fp32) top-4 at the first position (max diff 0.09 on the BF16 weights); on the HF checkpoint the capital-of-France text flips at a 0.003 logit gap in BF16 stepped decoding (F32 weights: batch and stepped agree with the F32 reference to 3.6e-5) and the Eiffel text now continues past the blank line in completions (chat still stops at the turn marker). The RWKV-6 Finch server was rechecked end to end: chat answers stop at the blank-line turn end on every chat route (`' Green.'`, finish `stop`/`end_turn`), `ignore_eos` runs past it to the token limit, and a two-paragraph question is collapsed to single newlines before the prompt (the authors' rule), giving the same answer from a file that carries the template name only |
| RWKV/v6-Finch-1B6-HF (RWKV-6, 1.6B) | direct `.bin` load (HF layout) | 32-token greedy texts from the direct server against the authors' remote code in BF16: 3 of 5 exact; the other two agree on the first generated token and diverge later in near-tie garbage continuations |
| pszemraj/griffin-c3t-8L-v0.02-fineweb (`recurrent_gemma`, trained, SiLU MLPs) | direct safetensors load | 32-token greedy texts from the direct server against transformers in F32: 5 of 5 exact; full-logit max diff 1.3e-4 at the capital prompt |
| Zyphra/Zamba2-1.2B and Zamba2-1.2B-Instruct-v2 | direct safetensors loads | 1.2B base: the German text's BF16 tie (16.125 vs 16.125) resolves identically in F32 (full-row max diff 5e-5, batch and stepped); Instruct-v2: 3 of 5 texts exact under `ignore_eos`, the other two differ only after the `<|im_end|>` token. Zamba2-7B-Instruct differs in shape (81 layers, `use_shared_attention_adapter=false`, `use_shared_mlp_adapter=true`, 2 memory blocks); only its config was checked |
| stefan-it/xlstm-german-wikipedia, PatrickHaller/lovecraft_xlstm | refused by name | these repositories use the authors' original xLSTM layout (`_xlstm_config`, `xlstm_block_stack` tensors with depthwise conv1d and learnable skip, sLSTM blocks possible); the loader refuses them with that reason instead of guessing |
| ethicalabs/xLSTM-7b-Instruct (transformers layout) | first shard header checked | all tensor names of the first shard map onto the `xlstm` layout; the 7B weights were not run |
| Zyphra/ZAYA1-8B (first shard by range request) | header and index checked | all 1283 tensor names map onto the `zaya` layout with the released shapes (q 1024, k/v-current 256/128, grouped conv 1280); the 8B weights were not run. ZAYA1.5-8B-Diffusion reports `model_type zaya` with `single_forward` and is refused by name (diffusion decoding is not plain autoregressive decoding) |
| Qwen/Qwen3-VL-2B-Instruct, text only | `qwen3_vl_text` path | four of four continuations identical to transformers |
| Qwen3-VL-2B-Instruct Q8_0 GGUF of the Qwen organisation (architecture `qwen3vl`) | the new `qwen3vl` alias | loads and generates; two of four continuations identical to the float32 transformers text, the others differ after 20 and 52 characters (Q8_0 against float32) |
| SmallDoge/Doge-320M, Doge-20M, Doge-60M, Doge-160M (dense `doge`) | per-query-head decays (`A` has `num_attention_heads` entries, Doge-320M/60M/160M) and per-key-head decays with Q/K norms (Doge-20M, transformers' built-in class shape); both layouts load; Q/K norms are both-or-none per model (the released remote-code files carry none and are refused when only one of the pair or only some layers carry them) | last-position logits against the authors' code / transformers' Doge class in F32 (eager): Doge-60M and Doge-160M to 4.7e-5 over the whole vocabulary with the weights expanded to F32 (the BF16 files themselves differ by 0.02..0.12 because the CPU projections round activations to the BF16 weight type, as llama.cpp does; with F32 weights the difference falls below 5e-5 on all five prompts, arg-max equal). Doge-20M against transformers' Doge class to 9.5e-6. Note: the Hub serves one checkpoint under both Doge-320M and Doge-60M (byte-identical safetensors and config), so they are not two independent checks |
| SmallDoge/Doge-20M-MoE-Instruct-SFT, Doge-20M-MoE-checkpoint, Doge-120M-MoE (`feed_forward.*` names, `model.word_embed.weight`) | cross-domain MoE routing | last-position logits against transformers' DogeCDMoE routing (per-token routing, gather over the product-key grid; the repositories' own batched `view(2, tokens, -1)` mixes tokens and their `topk` positions are used as expert ids without the gather): at most 6.2e-5 (20M-MoE), 3.0e-5 (20M-MoE-checkpoint), 3.6e-5 (120M-MoE), arg-max equal on five prompts each |
| EleutherAI/gpt-neo-125M (`gpt_neo`, 125M, safetensors) | direct safetensors load (`fllm-rs serve --model EleutherAI/gpt-neo-125M`, no conversion), alternating global/local layers (window 256 in the released config), learned positions | token ids of four texts (German with umlauts, code, emoji with several spaces, English) equal the transformers tokenizer; first greedy token and top-2 logits equal transformers in float32 (differences at most 1e-4 on the printed top-2 values, e.g. 2.2063 against 2.2063); server `/v1/completions` answers and a repeated request returns the same text (prompt cache) |
| facebook/opt-125m (`opt`, 125M, PyTorch bin) | direct load, pre-norm blocks (`do_layer_norm_before: true`, `word_embed_proj_dim` = hidden size), learned positions with offset 2, ReLU FFN | token ids of the same four texts equal the transformers tokenizer; first greedy token and top-2 logits equal transformers in float32 (e.g. 9.4452 against 9.4447); server `/v1/completions` answers and a repeated request returns the same text. facebook/opt-350m and facebook/opt-1.3b load directly too (projected embeddings folded, post-norm blocks, no final norm); numbers below in the OPT row of the llama.cpp-converter table and in docs/architectures.md |

### Card plan: Doge CUDA/HIP attention kernel (changed, not compiled or run here)

`rust/engine/cuda/attention.cu` (`doge_attention_kernel`) now reads one decay per query head
(`dtw[h]`, weights at `dtw + heads + h * kv_heads * dv`), matching `Stream::doge_attention` in
`rust/engine/src/backend/mod.rs`, the host packing in `rust/engine/src/rust_decoder.rs` and the
Vulkan shader. HIP compiles the same `.cu` file. To verify on a card:

```
cargo build --release --locked --features cuda -p fllm-engine --bin fllm-rs
./target/release/fllm-rs selftest-gpu --device cuda --json selftest-cuda.json
```

The selftest case `attention doge f16` (heads=4, kv_heads=2, a different decay per query head,
`rust/engine/src/backend/selftest.rs`) must pass against the CPU reference; the same case ran on
lavapipe for Vulkan. Also run a real Doge checkpoint through the server on the card, e.g.
`./target/release/fllm-rs serve --model SmallDoge/Doge-320M --device cuda` and compare 32 greedy
tokens with the CPU path at `--device cpu`.

Header-only checks (no weights downloaded) of what real repositories contain: Step-3.5-Flash Hub files use `moe.*` / `share_expert.*` names and
stacked expert tensors, which the new reader handles (shapes and dtypes read from the safetensors headers); the AutoRound repositories
store GPTQ tensors with zero points stored minus one, AutoRound-AWQ stores `qzeros` of all 8.

llama.cpp GGUF architecture names, checked on the headers of real files (`scripts/gguf_peek.py`, range requests, nothing downloaded except the BitNet file above):

| GGUF architecture | State |
| --- | --- |
| `bitnet-b1.58` (BitNet fork, `I2_S`) | loads (alias of `bitnet`, neox rotary pairs, I2_S decoder); the real 2B file was run, see above |
| `mimo2` (MiMo-V2(.6)-Flash) | loads as `mimo_v2` (same metadata keys and tensor names; the sliding-window pattern as 0/1 integers is accepted); only the header of `ggml-org/MiMo-V2.6-Flash-RL-GGUF` was read, the 160 GB model was not run |
| `step35` (Step-3.5-Flash) | **refused with the reason**: the file clamps the SwiGLU of the experts on layers 43 and 44 (limit 7) and of the shared expert on layer 44 (limit 16), and has a `rope_freqs.weight` of 64 entries for the scaled partial rotary of the full-attention layers; neither exists in fLLM. Header of `ggml-org/Step-3.5-Flash-GGUF` read |
| `glm5-next` (GLM-5.3-Flash) | **refused with the reason**: multi-stream residuals (`hyper_connection.*`), the sparse indexer and the KDA / latent hybrid (header of `unsloth/GLM-5.3-Flash-GGUF` read) |
| `qwen3vl`, `qwen3vlmoe` | the text model loads (alias, interleaved position axes), the vision part from the `clip` mmproj file (`qwen3vl_merger` with DeepStack); clicks on two screenshots with 14 targets equal llama.cpp to 1/1000 of the picture (Qwen3-VL-4B fine-tune, Q4_K_M) |
| `deepseek2`, `kimi-linear` | same names as fLLM's; no such file was run |

## Runs on accelerators (this audit)

Only the greedy-completion smoke test `scripts/gpu_arch_smoke.py`, `selftest-gpu` and `FLLM_LAYER_CHECK=1` ran the new architectures on an
accelerator (tiny random models, CPU against the device, same text expected). Nothing else in this document claims a GPU result.

Device: an NVIDIA RTX 2000 Ada Laptop GPU through the native Vulkan backend (`--device vulkan:1`, driver 595.99.02); CPU: the same machine's
processor. Each row is one tiny random-weight model, 12 greedy tokens, the text from the device against the text from the CPU:

| Model | Result |
| --- | --- |
| BitNet, Helium, Ministral, DeepSeek-V3.2, GLM-5 (DSA, index_topk above the sequence length), Kimi-Linear, XVERSE | same text |
| MiMo-V2-Flash, Step-3.5, Laguna | **different text on the first run**: `FLLM_LAYER_CHECK=1` showed layer 0 of the device differing from the host reference by 1.7 to 2.5 times its rms (a stablelm, glm4, phi, olmoe, gemma2 control showed 0.001 to 0.003). Cause found by comparing intermediate sums: the device multiplied the attention output by a per-head gate element by element (Laguna, Step-3.5) and had no value scale (MiMo-V2). Those attention layers now run on the host (`layer_host_reason`); the same text as the CPU on the second run, together with BitNet |

This shows the architectures load and run on that device and found one defect of the shared device path; it is not a performance or
accuracy measurement.

### Device operations for the per-head gate, the value scale and the sub-norms (2026-10-30)

The host fallback was replaced by device operations (`head_gate_mul`, `scale_inplace`; the BitNet sub-norms use the ordinary device RMS
norm). Tiny random models (`laguna`, `step3p5`, `mimo_v2_flash`, `bitnet`; f32 and f16 GGUF files, 12 greedy tokens, `scripts/gpu_arch_smoke.py`):

| Device | Backend | Result |
| --- | --- | --- |
| Radeon 840M (RADV, gfx1153) | Vulkan, `vulkan:0` | 8 of 8 files give the CPU's text; `FLLM_LAYER_CHECK=1`: every layer of all four models equals the host reference (max/rms 0.0000; the layers run on the device, no "run on the host" line); `selftest-gpu --only arch`: 23 of 23 checks ok including the new `head_gate` (sigmoid and softplus, errors 1e-7 .. 2e-7 against an f64 reference, tolerance 2e-6) and `scale` cases |
| RTX 2000 Ada Laptop | Vulkan, `vulkan:1` (native) | 8 of 8 files give the CPU's text; `selftest-gpu --only arch`: 23 of 23 ok, `head_gate` errors 9e-8 .. 3.6e-7, `scale` 3e-8 |
| Radeon 840M | HIP (ROCm 7.1, gfx1153) | prompt "the cat" (3 tokens), 8 of 8 files give the CPU's text; `selftest-gpu --only arch`: 16 of 16 ok, `head_gate` and `scale` errors 9e-8 .. 1.9e-7 / 3e-8. **The MiMo-V2 attention layers stay on the host on AMD GPUs** (`supports_value_scale`; `FLLM_HIP_VALUE_SCALE=1` lifts it): with them on the device the text differed and `FLLM_LAYER_CHECK=1` showed layer 0 differing in decode steps (max/rms 0.04 .. 0.2) while prefill agreed; the text also differed with the value scale patched out of the file (1.0), so the cause is the HIP attention path for this shape (per-layer KV head counts, sinks, value width half of the key width), not the new operations; not investigated further |
| RTX 2000 Ada Laptop (sm_89, built on the laptop with `FLLM_CUDA_ARCHS=89`) | CUDA | prompt "the cat": f32 files of all four models and `bitnet_f16` give the CPU's text; `selftest-gpu --only arch`: 26 of 26 ok, `head_gate` errors 9e-8 .. 1.3e-7, `scale` 3e-8. The f16 files of the other three models do not run on CUDA (`Unsupported quantization format` or no response; not looked into) |

**Prompts of 16 or more tokens failed on CUDA and HIP with an empty `Driver error:` for these tiny models** (`laguna`, `step3p5`, `bitnet`, and a plain tiny Qwen3 fixture that uses none of the new operations). Cause (found, fixed): attention for a prompt of 16 or more rows of one sequence, inside a forward pass, tried the tensor-core kernel (CUDA only), then the two decode kernels, and returned the last one's "not handled" code as an error when none of them covers the head width (16 here; 32, 80, 96 and others as well, the decode kernels take 64, 128 and 256). The general attention kernel, which handled these shapes before, is the last step again. The three-token prompt of the table above was chosen to avoid it. After the fix, on an RTX 2000 Ada Laptop (CUDA) and a Radeon 840M (HIP), the tiny `make-tiny-model` Llama and f32 GGUF files of `laguna`, `step3p5`, `bitnet` and a Qwen3 fixture (`scripts/hf_golden.py`) give the CPU's text at prompts of 3, 8, 16, 40 and 70 characters (the fixtures' tokenizers merge characters, so the token counts are lower); the same on Vulkan (`vulkan:1`, RTX 2000 Ada) for the CUDA laptop. New `selftest-gpu` attention cases (fast pass, head widths 16, 32 and 80, runs of 16 to 24 rows, inside and outside a forward pass) failed with the old code on both devices and pass now.

Metal, SYCL, wgpu, the NPU and the TPU backend do not
report `supports_head_gate` and keep the host fallback.

### Recurrent and linear-attention layers on the device (2026-10-31)

Devices: an RTX 2000 Ada laptop GPU (`cuda:0`, and `vulkan:1` through the NVIDIA driver) and a Radeon 840M (gfx1153; `hip:0`, and `vulkan` through RADV), both
in laptops that other measurements ran on at the same time.

* `selftest-gpu --only delta,kda,rwkv,arch` (Gated DeltaNet, KDA, RWKV-6/7, Mamba-1/2, ShortConv, the other `arch` operations) against the f64 / CPU
  references: 45 checks, 0 failed on `cuda:0`, `vulkan:1`, `vulkan` and `hip:0` (largest error 1.3e-5 against a tolerance of 2e-3).
* Tiny random fixtures made with `scripts/hf_golden.py` (rwkv7, rwkv6, kimi_linear, bailing_hybrid, qwen3_next, qwen3_5, mamba, mamba2, zamba2, falcon_h1,
  granitemoehybrid, bamba, jamba, lfm2, olmo_hybrid, nemotron_h; converted with `fllm-rs convert`), 16 greedy tokens through `scripts/gpu_arch_smoke.py`: the
  same text as the CPU for all 16 on each of the four devices. The start-up notes show what stays on the host: Kimi-Linear and Ling-3.0 their latent attention
  layer (1 of 4 layers), Zamba2 3 of 6 layers, Falcon-H1 the whole model (on the CPU, with the notice). The random models make near-ties unlikely to matter over 16
  tokens, but they are random weights: the text comparison proves that device and CPU agree, not that the model is meaningful.
* Real models, F16 GGUF files made with `fllm-rs convert` from the Hugging Face checkpoints, prompt "The Eiffel Tower is located in the city of", greedy: RWKV-7
  0.1B (`RWKV/RWKV7-Goose-World2.8-0.1B-HF`) gives the same 24 tokens as the CPU on `cuda:0`, `vulkan:1`, `vulkan` and `hip:0`. RWKV-6 1.6B
  (`RWKV/v6-Finch-1B6-HF`) on the Radeon laptop: `hip:0` and the CPU agree for the first 15 tokens and then differ at a near tie (the HIP text also differs
  between the default and `FLLM_CUDA_EXACT=1`); `vulkan` processed prompts of up to 1073 tokens at 20 tokens/s and answered "Vulkan device lost" for a 1135-token prompt
  (repeatedly, also after the recurrence was cut into pieces of 128 tokens per submission) while another process used the GPU; shorter prompts worked.
* Speed, one run each, 1130-token prompt and 96 generated tokens, while other runs used the same machines, so only the order of magnitude counts:

  | model | device | prompt tok/s | decode tok/s |
  | :--- | :--- | ---: | ---: |
  | RWKV-7 0.1B F16 | RTX 2000 Ada, CPU (28 threads) | 345 | 117 |
  | | `cuda:0` | 20700 | 450 |
  | | `vulkan:1` | 3000 | 190 |
  | | Radeon 840M laptop, CPU | 176 | 65 |
  | | `hip:0` | 3660 | 167 |
  | | `vulkan` (RADV) | 270 | 45 |
  | RWKV-6 1.6B F16 | Radeon 840M laptop, CPU | 56 | 10.6 |
  | | `hip:0` | 225 | 18.2 |
  | | `vulkan` (RADV) | 20 | about 4 |

  The recurrence of these runs is the serial kernel (one launch per layer and run, serial over the tokens inside it); the chunk-parallel form that came after is measured in
  the next list. The slow Vulkan numbers on the Radeon are
  not the recurrence: `FLLM_VK_PROFILE=8` for RWKV-7 0.1B shows `lin_f16` 85 %, `lin_f32` 12 % and `rwkv7_wkv_n64` 1.5 % of the GPU time, i.e. the F16 matrix
  product of the Vulkan backend (about 80 GMAC/s on this GPU) is what limits it. After the submission budget counted float weights eightfold, RWKV-6 1.6B
  processed prompts of 1192 and 1198 tokens on `vulkan` of the Radeon at 20 tok/s (it answered "Vulkan device lost" before).

### Chunk-parallel scan of the recurrent layers: comparison and devices

Gated DeltaNet, Kimi Delta Attention, RWKV-7, RWKV-6 and Mamba-2 are one recurrence per head, and `src/chunked_scan.rs` proves its chunked form equal to the
token-by-token form (f64, chunks of 16, 32 and 64, odd tails, with and without an initial state, final state included). Runs of 64 rows and more of these layers can
use it on CUDA, HIP and Vulkan devices ([gpu-backends.md](gpu-backends.md) section 3a); `FLLM_CHUNKED_SCAN` selects the form (`0` serial kernels, `1` scan, unset: the
device times both on the first prompt calls of every layer shape and keeps the faster one).

* `selftest-gpu --only delta,kda,rwkv,arch`, scan forced, prompts of 64 to 150 rows next to short runs and continued states, against the CPU references: 80 checks, 0 failed
  on `cuda:0`, `hip:0`, `vulkan:1` and `vulkan` (largest difference 2e-5, tolerance 2e-3).
* Tiny fixtures from `scripts/hf_golden.py` (rwkv7, rwkv6, kimi_linear, qwen3_next, qwen3_5, mamba2, bamba, granitemoehybrid, nemotron_h, falcon_h1, zamba2; f32 GGUF files
  made with `fllm-rs convert`), 16 greedy tokens through `scripts/gpu_arch_smoke.py` with a 26-character and a 146-character prompt, `FLLM_CHUNKED_SCAN=0` and
  `FLLM_CHUNKED_SCAN=1 FLLM_CHUNKED_SCAN_MIN=2` (the scan from 2 rows on): identical to the CPU's text on `vulkan:1` and `vulkan` (44 of 44 runs each) and on `cuda:0` and `hip:0` (42 of 44 each). The two exceptions on each of those are
  the Zamba2 fixture with one of the two prompts (the 26-character one on `cuda:0`, the 146-character one on `hip:0`), which differs in the same way with the serial kernels
  (`FLLM_CHUNKED_SCAN=0`): a near tie of that fixture's random weights between the CPU and the device, not the scan.
* Prompt speed, `fllm-rs bench --scenarios prefill` against `fllm-rs serve` (completions endpoint, the server's default batches, 2 repetitions - one on the Radeon -, tokens per second for prompts of 512 /
  2048 / 8192 tokens), serial kernels, scan forced, and the default `auto`. Machines: an RTX 2000 Ada laptop GPU (24 multiprocessors) and a Radeon 840M (4 compute units); other
  work ran on the same machines between the runs and sometimes during them, the Radeon in particular (so only differences of ten percent and more mean anything):

| model | device | serial kernels | scan forced (`FLLM_CHUNKED_SCAN=1`) | default (`auto`) |
| :--- | :--- | ---: | ---: | ---: |
| RWKV-7 0.1B F16 | RTX 2000 Ada, `cuda:0` | 19138 / 24578 / 25396 | 28065 / 30806 / 31067 | 28176 / 30737 / 31127 |
|  | RTX 2000 Ada, `vulkan:1` | 2923 / 2869 / 2866 | 3037 / 2970 / 2989 | 2997 / 2866 / 2871 |
|  | Radeon 840M, `hip:0` | 3685 / 3499 / 3513 | 2224 / 2236 / 2217 | 3704 / 3739 / - |
|  | Radeon 840M, `vulkan` (RADV) | 437 / 409 / - | 417 / 392 / - | 437 / 411 / - |
| RWKV-6 1.6B F16 | RTX 2000 Ada, `cuda:0` | 3760 / 3737 / 3777 | 3766 / 3696 / 3734 | 3760 / 3686 / 3742 |
|  | RTX 2000 Ada, `vulkan:1` | 268 / 267 / 266 | 267 / 266 / 265 | 268 / 246 / 255 |
|  | Radeon 840M, `hip:0` | 288 / 284 / - | 277 / 240 / - | 285 / 255 / - |
| Qwen3.5-0.8B Q4_K_M | RTX 2000 Ada, `cuda:0` | 10328 / 8223 / 5158 | 8616 / 7437 / 4860 | 10316 / 8356 / 5160 |
|  | RTX 2000 Ada, `vulkan:1` | 7436 / 6145 / 3569 | 5304 / 5000 / 3092 | 7095 / 6149 / 3562 |
|  | Radeon 840M, `vulkan` (RADV) | 992 / 996 / - | 655 / 702 / - | 1013 / 1010 / - |
| Qwen3.5-2B Q4_K_M | RTX 2000 Ada, `cuda:0` | 5773 / 5138 / 3734 | 5305 / 4820 / 3627 | 5781 / 5172 / 3739 |
|  | RTX 2000 Ada, `vulkan:1` | 4130 / 3694 / 2597 | 3437 / 3241 / 2340 | 4106 / 3719 / 2587 |

  On the Radeon (4 compute units) the scan is slower in every combination that was measured (RWKV-7 0.1B on `hip:0` 40 % slower, RWKV-6 1.6B 4 and 15 % slower, on `vulkan`
  RWKV-7 5 % and Qwen3.5-0.8B 30 % slower), and `auto` kept the serial kernels everywhere (a 533-row call of the Gated DeltaNet layers of Qwen3.5-0.8B took 2.7 ms serial and
  19.7 ms with the scan on `vulkan`). Qwen3.5 on `hip:0` is not in the table: the server failed to allocate device memory in every mode (the serial kernels too) while other work
  held the machine's shared memory. A dash is a prompt length that was not run on that device (8192 tokens on the Radeon, where other work used the GPU for most of the time).

  Where the scan wins the layers are bound by the per-token chain of the serial kernels (RWKV-7: four block-wide reductions per token), where it loses the serial kernel is
  already close to what the device can do and the scan, which does about twice the arithmetic, only adds work (Gated DeltaNet on the 24-multiprocessor GPU: 1.07 ms for the
  serial convolution and recurrence of a 533-row call of Qwen3.5-0.8B against 1.27 ms for the scan). The default therefore keeps the serial kernels there, and the measurement
  costs the first prompt a few percent. The scan is expected to win more often on GPUs with many more multiprocessors, where the serial kernels leave most of the device idle;
  that is not measured here.

### Sparse-attention indexer (DeepSeek-V3.2, GLM-5): comparison and devices

`scripts/hf_golden.py` has the fixtures `deepseek_v32_sparse` and `glm_moe_dsa_sparse` (`index_topk` 4, so from the fifth token on the
indexer drops keys; the older fixtures with `index_topk` 64 never drop one). Reference: transformers 5.22.1 on the build host, float32.
The indexer score of a key is `sum_h w_h * relu(q_h . k)`; keys whose heads are all in the ReLU dead zone score exactly 0 and
transformers' `topk` picks among such ties in an undefined order, so the fixtures use a stable `topk` (lower position first, as fLLM
does) and the builder chooses a seed in which the last kept and the first dropped score differ by more than 5e-4.

| Check | Result |
| --- | --- |
| Logits of every position, `scripts/verify_architectures.py`, f32 weights, f16 KV cache | `deepseek_v32_sparse` 1.7e-4 (12 tokens), 2.5e-4 (28), 1.8e-4 (33 and 36); `glm_moe_dsa_sparse` 3.5e-4 (12), 3.0e-4 (28, 33, 36), 2.2e-4 (40, 45); the selected positions of all 109 (layer, position) pairs equal those of transformers |
| The same fixtures with `FLLM_DSA=dense` (the earlier behaviour) | 0.57 / 0.64 relative: the test discriminates |
| `deepseek_v32_sparse` at 40 to 80 tokens, default f16 KV cache | 0.12 .. 0.13 relative at position 37 only: the attention output of that position agrees (below 1e-3) and the MoE output of layer 2 does not. With `FLLM_VERIFY_KV=f32` the same fixture matches at 3.3e-7 (40), 4.1e-7 (45) and 3.9e-7 (80 tokens), and transformers in float64 chooses the same experts as in float32 and matches fLLM with the f32 cache to below 1e-6 at all 45 positions (`TOKENS=45 python scripts/verify_precision.py deepseek_v32_sparse`): the flip is a near-tie of the router under the f16 rounding of the cached keys and values, not an indexer defect |
| Cached decoding: first K tokens as a batch, then one token per call (`FLLM_VERIFY_SPLIT`) | same logits as the single batch for both fixtures |
| Greedy server completions, 4 concurrent requests, `scripts/verify_generation.py` | 4 of 4 identical to transformers for both fixtures |

Devices (tiny fixtures; 16 greedy tokens through `scripts/gpu_arch_smoke.py`-style requests, device text against CPU text, a short and a 100-character prompt;
2026-10-30). Before the device kernels existed the default device run kept the dense device attention and gave a different text from the CPU (the
indexer cuts 4 of 19 tokens). Now the indexer, the top-k selection and the attention over the selected positions run on the device
(`Stream::dsa_select`, `Stream::dsa_attention`; `cuda/dsa.cu` for CUDA and HIP, `misc_dsa_keys`, `misc_dsa_scores`, `misc_dsa_topk`, `attn_sparse`
for Vulkan) and the text equals the CPU text for both fixtures on `cuda:0` (RTX 2000 Ada Laptop), `vulkan:1` (the same GPU through Vulkan),
`vulkan` (Radeon 840M, RADV) and `hip:0` (Radeon 840M, ROCm 7.1), with `FLLM_DSA=dense` the device text differs (the test discriminates). CUDA and HIP
convert F32 weights to F16 for their GEMMs, which flips a router near-tie of `deepseek_v32_sparse` against an F32 CPU run; the comparison there uses a
checkpoint whose weights were rounded to F16 first (then 8 of 8 combinations agree on both devices). Vulkan keeps F32 weights and agrees with the plain
F32 file. `selftest-gpu --only arch` has five `dsa` cases (indexer selection against an f64 reference with exact tie handling, then attention over the
selection against an f64 reference over the F16 cache; 4 to 64 heads, top-k 8 to 512, up to 1500 tokens, decode and prefill rows): 0 failed on all four devices
(errors 5.8e-8 to 1.6e-7, tolerance 2e-5). Metal, SYCL, wgpu: no kernels, unchanged. No real 685B / 753B checkpoint was run. Memory: the key store costs
`slots x index_head_dim x 4` bytes per indexer layer on the device (an f32 copy of the indexer keys, as on the host).

### Models added with their own decoders (device behaviour)

Tiny random fixtures (weights rounded to F16 first, so that the CPU and the F16 device GEMMs read the same values), 16 greedy tokens through
`scripts/gpu_arch_smoke.py`-style requests, a 100-character and a 7-character prompt, device text against CPU text, 2026-10-31:

| Model | `cuda:0` (RTX 2000 Ada Laptop) | `vulkan:1` (same GPU) | `vulkan` (Radeon 840M) | `hip:0` (Radeon 840M) | What runs on the device |
| --- | --- | --- | --- | --- | --- |
| DeepSeek-V3.2, GLM-5 sparse fixtures | same | same | same | same | everything, including the indexer and the sparse attention |
| Hy4 | same | same | same | same | everything: hyper-connections, latent attention with gate and sinks, tail-rotated indexer with sparse attention, clamped SwiGLU feed-forward |
| Ling-3.0 | same | same | same | same | the latent attention layer (its three Kimi delta layers ran on the host in this check; they have a device path of their own) |
| GLM-5-Next | same | same | same | same for 15 of 16 tokens (the 16th differs: F16 GEMMs of HIP on a near tie) | everything: Sinkhorn hyper-connections, device Kimi delta layers, latent attention without rotary values, k-pool indexer, clamped feed-forward |
| LongCat-Flash | same | same | same | same | everything; the shortcut experts: device routing on CUDA, host routing with device experts on HIP and Vulkan (2026-10-31, see below) |
| MiniMax-M3 | same | same | same | same | everything: block indexer, block-sparse attention, sigmoid-routed experts, dense layers (see below) |
| Inkling | same | same | same | same | everything: convolutions, relative-position attention, experts (routing on the host) (see below) |
| DeepSeek-V4 | same (7-, 100- and 294-character prompts; three different prompts at once also) | same | same | same | everything: hyper-connections, the compressors, window and compressed attention with the indexer selection, the per-sequence state, the clamped SwiGLU experts; the routers and hash tables of the MoE layers run on the host (one log line) |
| Qwen3.8-Flash-Next (`qwen4_exp_wide`) | same | same | same | same | everything: gated streams, n-gram embeddings (hash on the host), token indexer with sparse attention, delta and MoE layers. A 300-character prompt is the same on both Vulkan devices and on `cuda:0` / `hip:0` with `FLLM_CUDA_EXACT=1`; with the default F16 prompt GEMMs those two differ after about 5 tokens (near-tied router of the random model, see the CHANGELOG) |

#### MiniMax-M3, Inkling and LongCat-Flash on devices (2026-10-31)

Tiny random fixtures from `scripts/hf_golden.py` (`minimax_m3_vl_text`, `inkling`, `longcat_flash`; transformers 5.19 as installed on the build host), converted with `fllm-rs convert` (CUDA and HIP: weights rounded to F16 first and stored as F32, because the F16 GGUF files of these fixtures do not run on CUDA, a known limit; Vulkan: the plain F32 files), 16 greedy tokens through `scripts/gpu_arch_smoke.py`-style requests, a 100-character and a 7-character prompt, device text against the CPU text of the same file: **the same text in all 24 combinations** (3 models x 2 prompts x `cuda:0` RTX 2000 Ada Laptop, `vulkan:1` same GPU, `vulkan` Radeon 840M, `hip:0` Radeon 840M). The fixtures cut the context (M3: blocks of 4 keys, 2 blocks and the newest one kept), and `FLLM_DSA=dense` gives another text on the device, so the comparison discriminates. The CPU text of all three models is unchanged against the build before this change.
`FLLM_LAYER_CHECK=1` (every device layer against the model's own CPU pass on the same input, prompt of 86 rows and decode steps), largest `max|dev-host| / rms` per layer: Inkling 2e-4 (Vulkan), 5e-4 (CUDA, HIP); MiniMax-M3 4.4e-3 in the first layer, below 2.5e-3 elsewhere (the device keeps keys and values in the f16 KV cache, the CPU pass in f32); LongCat-Flash 2e-4 on Vulkan, 2.2e-3 on CUDA and HIP. On CUDA and HIP the prompt pair of layers 0..1 of LongCat-Flash shows 0.75 / 0.52 (max / rms 1.44) for 86 rows while the mean is 0.003: one token goes to another expert at a near tie of the router under F16 GEMMs (decode steps and the Vulkan run agree to 1e-3 / 2e-4).
`selftest-gpu --only arch` (new cases `block sparse` 7, `conv resid` 4, `rel attention` 6) and `--only moe` (`moe zero fold` 4): 0 failed on all four devices; errors 5.6e-8 .. 1.6e-7 against tolerances of 2e-5 (block sparse, rel attention), 1e-5 (conv resid), 1e-6 (zero fold) - the products are sums of a few hundred terms of size 1 in f32, and the references round the cache to F16 exactly like the device; `moe zero fold` is CUDA only (HIP and Vulkan have no device routing: skipped). The 5000-token `block sparse` case takes 44 ms on `cuda:0`, 133 ms through `vulkan:1` and 84 s on `hip:0` of the Radeon 840M (the whole case, 5000 rows scored one after the other).
Not run: the real checkpoints; Metal, SYCL, wgpu and NPU run these models on the CPU with a notice.


Ling-3.0 had the same text before; the table shows what changed on the device. Metal was not run for any model. A device column marked "CPU (notice)"
means the engine printed that the model cannot run on that backend and continued on the CPU.

## Open gaps

Not implemented, ordered by how many current models need them:

1. **Multi-stream residuals ("hyper-connections", mHC/iHC)** on accelerators for the rest of the models, and for Motif at all.

   Hy4, GLM-5-Next and DeepSeek-V4 run them on CUDA, HIP and Vulkan (`hc_mix`, `hc_combine`); Qwen3.8-Flash-Next has its own gated streams on the devices. Missing device
   kernels: the MTP head of DeepSeek-V4 and its FP8 / FP4 Hub weight formats, the device routing of its sqrtsoftplus and hash-routed MoE layers (they are routed on the host), and, on Metal, SYCL, wgpu and the NPUs, the block-sparse attention of MiniMax-M3 and the convolutions and
   relative position bias of Inkling (those models run on the CPU there). The routing of the Inkling experts, and of the LongCat-Flash shortcut experts on HIP and Vulkan, runs on the host.
2. **The DeepSeek-V3.2 / GLM-5 indexer on Metal, SYCL and wgpu; the pooled (GLM-5-Next) and tail-rotated (Hy4) indexers on every device.** CUDA, HIP and
   Vulkan run the plain indexer (selection and sparse attention) on the device; the other backends attend densely (exact up to `index_topk` tokens)
   or run the layers on the host (`FLLM_DSA=exact`). A real 685B / 753B checkpoint was not run.
3. **KDA variants**: Ling-3.0 (bounded forget gate, rotary latent attention with a head gate, Hub layout `attention.*`),
   GLM-5-Next, Kimi K3 (attention residual blocks, `situ` activation, latent MoE, MXFP4 compressed-tensors).
3. **Kimi K3 details**: the MXFP4 compressed-tensors Hub weights are not read (convert from a bf16 export); the transformers 5 library has no K3 class and the repository's modeling file needs `fla`, so the delta layers with full-rank gates are checked only through the shared KDA code, not against K3's own reference.
4. **HRM-Text**: its own recurrent mechanism. JetMoE and Doge run on the CPU (rows above); JetMoE's attention has no device kernel yet.
5. **LongCat-Flash-Lite** (n-gram embeddings), **MiniMax-M1**
   (lightning attention).
6. Vision towers beyond Qwen-VL; any audio model.
7. The quantization formats listed as "no" above (HQQ, torchao, Quark, EETQ, QuIP#, SpQR, VPTQ, HIGGS, fp_quant, BitBLAS / IPEX repacks): each has a clear converter error.

A 2.8T or 1T model cannot run on a laptop whatever the architecture support is; "T" means the layer maths is right on a
tiny random model, not that a real checkpoint of that size was run.

## Snapshot against artificialanalysis.ai (2026-10-13, statuses updated 2026-10-30)

Snapshot of 2026-10-13. Source: the open-weights views of <https://artificialanalysis.ai/models/open-source>
(overall list, size classes `tiny`, `small`, `medium`, `large`). Artificial Analysis shows only the top 12 of each
size class on a page (tiny: 12 of 49, medium: 12 of 65, ...), so this table covers the **43 distinct open
models that are visible there**, not every open model AA tracks. Reasoning-effort variants of one checkpoint
(for example "Qwen3.8 27B (Xhigh / Medium / Low)") are one row. Closed models (GPT, Claude, Gemini, Grok) are out of scope.

Architecture names come from each model's `config.json` on the Hugging Face hub (`architectures` / `model_type`).

Status legend:

* **V** supported and verified: fLLM's conversion of a tiny random checkpoint of that architecture matches
  `transformers` (logits, `scripts/verify_architectures.py`, relative difference < 2e-3). "+GGUF" means a real
  llama.cpp-style GGUF was additionally run and compared with llama.cpp (a build of ggml-org/llama.cpp, used only as a
  reference program).
* **U** supported but not (fully) verified, see note.
* **N** not supported (reason given). `--device cpu` is the only way to run anything new in this table; the GPU
  backend rejects the new layer types with an explanatory error.

"Verified" never means "the real checkpoint was compared with `transformers`": none of the large checkpoints fit
into the 30 GB test machine.

## Result

| | count |
| --- | --- |
| open models visible on AA (distinct) | 43 |
| V verified (architecture, tiny checkpoint vs `transformers` or the model's remote code) | 28 |
| U supported, but not fully verified or with a documented gap | 2 (LFM2.5, K2 Horizon 375B) |
| N not supported | 13 |

Newly supported by this work: Muse Glimmer, K2 Horizon MoE/MoVA (36B A4B, and the 375B A23B text model except its
partial rope), G9v3, Nemotron-H with latent experts (Nemotron 3 Super / Ultra), llama.cpp `nemotron_h_moe`
GGUFs (Nemotron 3 Nano), and Qwen3.8 27B GGUF checks.

## Home-user models first (8-24 GB VRAM at 4-bit)

| Model (AA rank in class) | Params | HF architecture | GGUF architecture | Status | Notes |
| --- | --- | --- | --- | --- | --- |
| Qwen3.8 27B (small #1) | 27B dense | `Qwen3_5ForConditionalGeneration` / `qwen3_5_text` | `qwen35` | V +GGUF | Same layers as Qwen3.5 (gated DeltaNet + gated attention). The unsloth Q4_0 file loads, layer sums agree with llama.cpp within ~0.5 %, greedy text equals llama.cpp wherever the next token is not a near tie. `output_gate_type: swish` is not read by `transformers` 5.19; llama.cpp ignores it too. Vision tower and MTP head are not imported. |
| K2 Horizon MoVA 36B A4B (small #4) | 36B / 4B active | `K2HorizonForCausalLM` | `k2-horizon` | V (tiny) +GGUF | New: sigmoid MoE with selection bias, shared expert, leading dense layers, grouped RMSNorm, softplus attention gate and routed value experts ("MoVA"). Verified against the model's own remote code. IFM's Q4_K_M GGUF (22 GB) gives the same 24 tokens as llama.cpp on three prompts, 2.1 tok/s on 10 CPU cores. |
| G9v3-39A5B (small #5) | 39B / 5B | `G9v3ForCausalLM` | `g9v3` | V (tiny), U (GGUF) | New: DeepSeek-style sigmoid MoE (320 experts, top 32) with per-head sigmoid-gated attention. Verified against the model's remote code. The community GGUFs (arch `g9v3`) are accepted by name, rope pairing of those files is not checked (no reference program knows the arch). |
| K2 Horizon 7B / 3.7B / 0.9B (small/tiny) | dense | `K2HorizonForCausalLM` | `k2-horizon` | V | The converter writes `attention.group_norm_groups` and converts dense checkpoints. Grouped RMSNorm is implemented on CPU, CUDA (compiled) and Vulkan (verified with software rasterizer). |
| Muse Glimmer 30B (small #9) | 30B dense | `MuseGlimmerForConditionalGeneration` | `muse-glimmer` | V +GGUF | New. Gemma-style sandwich norms with `1+w` folded in the GGUF, silu MLP, per-head sigmoid gate, weightless QK norm (q scaled by 3.87), NoPE global layers, embedding RMSNorm, logits * 0.196 then tanh cap 20. Unsloth Q4_K_XL produces the same 40 tokens as llama.cpp. Vision tower not imported. |
| Qwen3.6 35B A3B (small) | 35B / 3B | `Qwen3_5MoeForConditionalGeneration` | `qwen35moe` | V (+GGUF runs) | Previously supported. |
| Gemma 4 26B A4B, Gemma 4 31B (small) | 26B / 31B | `Gemma4ForConditionalGeneration` | `gemma4` | V | Supported and verified against transformers 5.19: heterogeneous sliding (256 x 8) and global (512 x 2) layers, K = V, proportional rope, dense + MoE block, per-layer embeddings and shared KV layers (E2B/E4B). Layered KV cache layout across CPU and accelerator traits. |
| MiniCPM5 2B / 1B, G9v3-3B, Nanbeige4.1-3B (tiny) | dense | `LlamaForCausalLM` | `llama` | V | Tokenizer `minicpm5` exists. |
| Granite 4.2 3B (tiny) | dense | `GraniteForCausalLM` | `granite` | V | |
| Phi-4 Mini (tiny) | 3.8B | `Phi3ForCausalLM` | `phi3` | V | LongRoPE. |
| Qwen3.5 2B / 0.8B (tiny) | | `Qwen3_5ForConditionalGeneration` | `qwen35` | V +GGUF | 0.8B GGUF was compared earlier. |
| LFM2.5 2.6B (tiny) | | `Lfm2ForCausalLM` | `lfm2` | U | Implemented; reference comparison still pending, CPU only. |

## Medium (25-130B)

| Model | Params | HF architecture | Status | Notes |
| --- | --- | --- | --- | --- |
| Ling-3.0-flash(-VL/-Fin) | 124B / 5.5B | `BailingMoeV3ForCausalLM` (`bailing_hybrid`) | **N** | MLA mixed with KDA layers like Kimi-Linear (which is supported and verified), but with a bounded forget gate, direct (not low-rank) gate projections, rotary latent attention with a head-wise output gate and the Hub tensor names `attention.*`. |
| Qwen3.5 122B A10B | | `qwen3_5_moe` | V | |
| Mistral Medium 3.5 128B | dense | `Mistral3ForConditionalGeneration` / `ministral3` | V | Text model only. |
| Nemotron 3 Super 120B A12B | | `NemotronHForCausalLM` | V (tiny, new) | Needs the latent expert projections added here (`moe_latent_size: 1024`). Real weights not run (120B). |
| HyperNova 60B, gpt-oss-120b | | `GptOssForCausalLM` | V | MXFP4 import. |
| K2 Think V2 70B | dense | `LlamaForCausalLM` | V | |
| LongCat Flash Lite | 68.5B / 3B | `LongcatFlashNgramForCausalLM` | **T (tiny checkpoint)** | n-gram embeddings (hashed over the previous tokens of the sequence, kept per sequence outside the KV cache) plus the LongCat dual-sublayer topology; logits 1.5e-4 relative to the model's own code on a tiny random checkpoint, greedy generation identical to it on the CPU and, with every layer on the device, on Vulkan (lavapipe). The embeddings are computed on the host. Also identical on a Tesla T4. |
| Mistral Small 4 119B | | `mistral4` (MLA MoE) | V | |
| Qwen3 Next 80B A3B | | `Qwen3NextForCausalLM` | V | |
| Nemotron 3 Nano 30B A3B (not in the top 12, checked as a real GGUF) | | `NemotronHForCausalLM` | V (tiny) +GGUF | The llama.cpp GGUF uses architecture `nemotron_h_moe` and per-layer arrays for `head_count_kv` / `feed_forward_length`; both were unsupported before. Unsloth Q4_0 loads, text equals llama.cpp on peaked prompts. |

## Large (> 150B), not practical at home, listed for completeness

| Model | Params | HF architecture | Status | Reason |
| --- | --- | --- | --- | --- |
| MiMo-V2.6-Pro / -Flash | 1.0T / 309B | `MiMoV2ForCausalLM` | V (tiny) | The `mimo_v2_flash` layer is supported (different KV heads for sliding and global layers, sinks, value scale, partial rope) and matches transformers on a tiny checkpoint; the real checkpoints (FP8, 309B and 1.0T) were not run. Pro-specific differences, if any, are unchecked. |
| GLM-5.3 (Max / Low) | 753B | `GlmMoeDsaForCausalLM` | V (tiny, dense attention) | MLA + MoE as before; the indexer tensors are dropped and attention is dense, which is exact up to 2048 tokens of context (see Open gaps). |
| GLM-5.3-Flash | 320B | `Glm5NextForConditionalGeneration` | V (tiny, CPU) | KDA linear attention + k-pool DSA + multi-stream residuals (`mhc`) as in `glm5_next`; text part only, checkpoint not run. |
| Kimi K3 | 2.8T | `KimiK3ForConditionalGeneration` | **T (latent attention part)** | Converter and CPU decoder for SiTU, attention residual blocks, latent MoE with norm, output-gated latent attention and full-rank KDA gates; MXFP4 Hub weights are not read. |
| Qwen3.8 2.4T A95B | 2.4T | `Qwen3_5MoeForCausalLM` | V (arch) | Same layers as Qwen3.5-MoE; too large to run. |

| Qwen3.8-Flash-Next | 180B / 6B | `Qwen4ExpForConditionalGeneration` | **T** | Text part on the CPU and on CUDA, HIP and Vulkan devices (streams, n-gram embeddings, token indexer); the vision tower is not imported; the 90 GiB n-gram table needs a machine with that much memory. |
| DeepSeek V4.1 Flash, V4 Pro 0813 | 552B, 1.6T | `DeepseekV41ForCausalLM`, `DeepseekV4ForCausalLM` | V (tiny, CPU, CUDA, HIP, Vulkan) | Hyper-connections, compressed/sparse attention, hash routing as in `deepseek_v4`; the V4.1 engram embeddings are not implemented. Checkpoints not run. |
| Motif 3 | 314B | `MotifForCausalLM` | **N** | GDLA attention, multi-stream residuals, PolyNorm activation. |
| MiniMax-M3 | 428B | `MiniMaxM3SparseForConditionalGeneration` | V (tiny, CPU) | Block-sparse attention index on top of MiniMax-M2, `swigluoai`, as in `minimax_m3_vl_text`; text part only, checkpoint not run. |
| Inkling | 975B | `InklingForConditionalGeneration` | V (tiny, CPU) | Short convs, relative position tables, log scaling, shared expert sink as in `inkling_text`; text part only, checkpoint not run. |
| Nemotron 3 Ultra | 550B / 55B | `NemotronHForCausalLM` | V (tiny, new) | Latent MoE, same code as Super. MTP head is not imported. |
| K2 Horizon 375B A23B | 375B / 23B | `K2HorizonForCausalLM` | U | MoE path verified (tiny). The checkpoint uses `rope_head_dim: 64` < `head_dim: 128` with an interleaved partial layout; the converter rejects it instead of guessing. |

## Priority of the gaps

1. Ling-3.0-flash (124B, 5 GB active at 4-bit with CPU offload) - KDA layers, which are also needed by Kimi-Linear/K3 and GLM-5.3-Flash.
2. LongCat Flash Lite, Qwen3.8-Flash-Next (n-gram embeddings, hyper-connections): small active size but exotic layers.
3. The 300B+ models (MiMo, GLM, DeepSeek V4, Kimi K3, MiniMax-M3, Inkling, Motif): not usable on a home machine, and each
   adds sparse attention indexers or multi-stream residuals; worth doing only after the above.

## Real GGUF runs (CPU, 10 cores)

| File | Result |
| --- | --- |
| unsloth Muse-Glimmer-30B-UD-Q4_K_XL | 40 greedy tokens identical to llama.cpp for the 68-token chat prompt and the multi-turn prompt. 3.9 tok/s. Found and fixed: GGUF rope is interleaved with permuted Q/K rows (llama style), not NeoX. |
| unsloth Qwen3.8-27B-Q4_0 | Layer-output sums within 0.5 % of llama.cpp over 64 layers; `1, 2, 3 ...`, the arithmetic prompt (`391`) and the first tokens of two other peaked prompts are identical; flat prompts diverge at near ties (the top-2 log-probabilities differ by 0.27). 5.4 tok/s. |
| unsloth Nemotron-3-Nano-30B-A3B-Q4_0 | Loads after the `nemotron_h_moe` / per-layer-array fixes; first tokens equal llama.cpp on peaked prompts. |
| IFM K2-Horizon-MoVA-36B-A4B-Q4_K_M | 24 greedy tokens identical to llama.cpp on three prompts (counting, chemistry facts, numpy code). Exercises MoE, value experts, softplus gate and grouped norms. |
| ggml-org NemoChonk-Nano-95B-A7B-Preview-MXFP4 (first 8 blocks, range-sliced) | Greedy continuation identical to llama.cpp on the 12-token id prompt (top-5 log-probability spread 1.3..2.4 per step). Full file not run. Ling-3.2 IQ2_XXS: 12 of 12 greedy steps agree on a 12-block early slice; a renumbered late slice (blocks 34–41, clamped experts) diverges on some prompts through router ties at quantization scale (see the Ling-3.2 row). |

## Recent updates (2026-12)

* **Qwen 4 (`qwen4`, `qwen4_moe`)**: checkpoint conversion, GGUF metadata translation (`rust/engine/src/qwen4_gguf.rs`, `rust/checkpoint/src/qwen4_exp.rs`), experimental host/device decoder (`rust/engine/src/rust_decoder/qwen4.rs`), single-layer NextN MTP support (`blk.40` / trunk field stripping in `rust/engine/src/rust_decoder.rs`), WebUI/engine `reasoning_effort` (`xhigh`) controls, and `qwen4`/`qwen4_moe` fixtures in `scripts/hf_golden.py`.
* **Late-2026 HF & Artificial Analysis models**: `lfm3` (`LiquidAI/LFM3-1.7B`, `LiquidAI/LFM3-VL-2B` with SWA RoPE & gated projections in `rust/checkpoint/src/plan.rs`), `minicpm5_moe` (`openbmb/MiniCPM5-15B-A2.5B` with gated Q projections & 160-expert MoE), `nanbeige4.3` (`Nanbeige/Nanbeige4.3-33B`), `bailing_moe_v3_vl` (`inclusionAI/Ling-3.2-air` / `Ling-3.2-flash` in `rust/checkpoint/src/kimi_linear.rs`), `nemotron3-nano` / `nemotron3.5`, and `inkling2:mini`, all registered in `rust/engine/src/catalog.toml`.
* **Pure-Rust Image Generation (`image_gen/`)**: the v0.2.5 `diffusion.rs` placeholder (word hashing, trigonometric formula, bilinear upscaling, fake video) has been removed. `rust/engine/src/image_gen/` implements strict diffusers directory **and single-file** loaders (`formats.rs`: `.safetensors`, ComfyUI/BFL keys with/without `model.diffusion_model.`, FP8 / scaled FP8, and `.gguf` preserving native quantized bytes with zero-dequantization fused `qkv`/`linear1` slicing and `final_layer` `[shift, scale]` ↔ `[scale, shift]` swap; family auto-detected strictly from tensor names & shapes), standalone encoders & VAE (`qwen_3_4b`, `clip_l`, `t5xxl` `fp16`/`fp8`/GGUF, original BFL `ae.safetensors` with reversed `decoder.up.{N-1..0}` order), verified ungated HF defaults (`Comfy-Org/z_image_turbo`, `comfyanonymous/flux_text_encoders`, `Tongyi-MAI/Z-Image-Turbo`, `openai/clip-vit-large-patch14`, `unsloth/FLUX.1-schnell`, `black-forest-labs/FLUX.2-klein-4B`) with `files_used` reporting, dynamic per-request LoRA overlay (`lora.rs`: `diffusers`, `ComfyUI`, `kohya`, never mutating base weights), and `ZImagePipeline`, `FluxPipeline` (`dev`/`schnell`), and **`Flux2KleinPipeline`** (`flux2.rs`: Qwen3 multi-layer `(9, 18, 27)` conditioning, 4D RoPE, shared modulation, SwiGLU double/single blocks, `compute_empirical_mu`, `AutoencoderKLFlux2` `bn` stats, diffusers dir and BFL/GGUF single-file). Model references accept local dirs/files, `owner/repo:path/to/file`, and `hf://owner/repo/path/to/file`. Proven on real GPUs: Z-Image-Turbo BF16 512×512 on L4/T4 (44.3–45.2 dB PSNR vs diffusers, 0 CPU fallbacks, 40/40 image selftests) and Q8_0 on T4 (41.5 dB PSNR); FLUX.1-schnell from a Q4_K_S GGUF with the default encoder files on T4 (times in [colab-t4-2026-12.md](colab-t4-2026-12.md#5-image-generation)). `Flux2KleinPipeline` is unit-tested on CPU against real `diffusers` tiny fixtures (`scripts/generate_flux2_fixtures.py`, 0 CPU fallbacks, `<= 1e-4` relative error) and header-checked against `black-forest-labs/FLUX.2-klein-4B` (`169` diffusers / `149` BFL / `251` VAE tensors) and `unsloth/FLUX.2-klein-4B-GGUF` (`149` tensors); its real-model GPU run (`flux2_real_model_stages` + `scripts/generate_flux2_real_refs.py`) has not been executed yet. Single-file ST/FP8/GGUF, standalone encoders, `ae.safetensors`, and LoRA paths are unit-tested on CPU against fixture equivalents (header-checked against real public HF repos via range requests; of the single-file formats only the FLUX.1 GGUF with its FP8 T5 and single-file VAE has run on a GPU with the real model). Video generation (`/v1/videos/generations`) is implemented in `video_gen/` (see [video-status.md](video-status.md)).
* **Colab verification & benchmarks**: `scripts/colab/verify_all.py` and `scripts/colab/compare.py` updated for the new checkpoints and media generation smoke checks.

## How the checks were done

* `scripts/hf_golden.py` builds tiny random checkpoints (new fixtures: `muse_glimmer`, `nemotron_h_latent`,
  `k2_horizon_moe`, `k2_horizon_mova`, `g9v3`; the last three use the models' remote code, see the comments in the
  script) and `scripts/verify_architectures.py` compares all positions' logits with `transformers` 5.19.
  Results: Muse 6.2e-4 (12 tokens) / 1.6e-3 (70 tokens), Nemotron latent 1.4e-4, K2 MoE 1.9e-4, K2 MoVA 1.5e-4
  (2.1e-4 for 60 tokens), G9v3 1.6e-4, no arg-max mismatch.
* GGUF files were compared with a CPU build of llama.cpp (`llama-completion`, `llama-eval-callback`) used as an
  independent reference program; no llama.cpp code is part of fLLM.
* `scripts/verify_generation.py` reports a 1-of-4 text mismatch for both `nemotron_h` and the new latent variant
  (random models, near ties); it predates this work.

## llama.cpp-converter files: the permanent check

On files written by llama.cpp's own converter, the reference is llama.cpp itself: fLLM must reproduce
llama.cpp's logits on that file. `rust/engine/tests/llama_cpp_fixtures.rs` checks this in CI against the
tiny fixtures in `rust/engine/tests/fixtures/llama-cpp/` (one per loader layout: llama, qwen3, qwen3moe,
smollm3, olmo, bloom, falcon, ministral3, mamba2, gpt-oss, deepseek2, dbrx and baichuan), comparing the full logit
row by token id at `1e-4`, for the prompt pass and for token-by-token decoding. The expected rows in
`llama-logits.json` are llama.cpp's logits (F32 KV cache, flash attention off) for two fixed prompts
per fixture.

The wider audit behind the fixtures (`scripts/gguf_audit.py`, prompt lengths 1, 2, 4, 12 and 40, batch
and token-by-token, by token id) measured the following on tiny random checkpoints. Rule 1 is fLLM on
llama.cpp's file against llama.cpp on the same file; rule 2 is fLLM on this converter's file against
transformers. Both must stay within `1e-4` unless the cause column names the operation.

| Architecture (GGUF) | Rule 1 | Rule 2 | Cause where rule 1 exceeds 1e-4, or llama.cpp vs transformers |
| --- | --- | --- | --- |
| llama, qwen2, qwen3, qwen3moe, mistral, ministral3, granite, granitemoe, stablelm, exaone4, ernie4_5, glm, glm4, glm4moe, apertus, arcee, bamba (granitehybrid), jais2, hunyuan-dense, mixtral, olmo, olmo2, olmo3, olmoe, qwen2moe, seed_oss, smollm3, xverse, nemotron, lfm2, cohere2, laguna, minimax-m2, gpt-oss, deepseek2, deepseek4-equivalent deepseek-v3 file | ≤ 3e-6 | ≤ 3e-6 | llama.cpp vs transformers is large for some of these (gpt-oss 0.08: its graph clamps SwiGLU at 7.0 where the reference model's limit is 2.0, and its rope truncates the YaRN correction dims by default; deepseek-v2/v3 0.3–1.2: its graph ranks expert groups by the sum of the two best scores where the reference model ranks by the best; laguna 3.7: its loader derives another sliding pattern than the file's; cohere2 0.08: its converter omits the sliding pattern its loader then derives). Each file follows its own writer's rule in fLLM, so both rules hold. |
| qwen3_5, qwen3_5_moe | 1.5e-5 | 3e-5 | — |
| bloom, starcoder2, gemma3 | 2e-5 … 5e-5 | ≤ 6e-6 | the F16 GELU table (below) |
| gemma, gemma2 | 1.5e-4, 4.3e-4 | ≤ 6e-6 | llama.cpp's CPU GELU rounds through an F16 lookup table (`GGML_GELU_FP16`, ggml-cpu/vec.h). fLLM reproduces the table on llama.cpp's files (identical inputs agree to 3e-7), but a gate value landing within one F32 ULP of an F16 rounding boundary flips the entry by one F16 ULP (≈1e-3 in the activation), which no two GEMMs can agree on. Proven by exact numbers: llama.cpp's own gate/up values through the table match its geglu output to 3e-7, while the same row computed from the reference model's values differs by 6.9e-4 exactly at the boundary entry. |
| falcon | 1.6e-4 | 1.3e-6 | same F16 GELU table boundary effect (llama.cpp's falcon graph runs the tanh-form GELU; the reference model uses erf) |
| gpt2 | 2.2e-4 (token-by-token at 40 tokens; batch ≤ 1e-5) | 1.2e-6 | same F16 GELU table boundary effect |
| phi | 1.0e-4 | 1.8e-6 | the F16 GELU table boundary effect (above); llama.cpp vs transformers 1.3e-3 is that same table against the reference model's erf GELU |
| phi3 | 1.4e-6 | 1.5e-6 | — |
| rwkv6 | 7.9e-6 | 4.4e-6 | llama.cpp's converter (`conversion/rwkv.py`) fuses five mixing vectors (w,k,v,r,g); the loader reads the stack by its element count. The tiny fixture uses the released extra dims (32/64). |
| rwkv7 | 8.3e-6 | 1.8e-5 | llama.cpp's graph normalises each head with eps 64e-5 hardcoded (`src/models/rwkv7-base.cpp`), so the tiny fixture uses the released head size 64; with head size 16 its own file disagrees with the reference by about 7 (its graph, not the weights). |
| zaya (zaya1) | 1.6e-7 | 1.3e-7 | llama.cpp writes `zaya1` (folded residual biases, fused value projection, permuted grouped convolution); the loader view maps it onto `zaya`. Its converter drops the sliding layers and their rope base, so the rule-1 fixture uses the released all-hybrid shape of ZAYA1-8B (one sliding layer in the rule-2 fixture still checks the window). |
| recurrent_gemma, xlstm, zamba2 | not measured (no llama.cpp converter or graph) | 7.2e-7, 1.1e-6, 1.2e-7 | direct safetensors loads match transformers by the same amounts (see the rows above); llama.cpp has no `RecurrentGemmaForCausalLM`, `xLSTMForCausalLM` or `Zamba2ForCausalLM` class in `conversion/`. |
| bailingmoe3 (Ling-3.2), nemochonk | passing in committed tests (see cause) | not measured | included through the committed tiny-fixture tests in `rust/engine/src/hybrid_tests.rs` (`bailingmoe3_text_matches_llama_cpp_on_the_tiny_fixture`, `bailingmoe3_sections_match_llama_cpp_on_the_tiny_fixture`, `nemochonk_matches_llama_cpp_on_the_tiny_fixture`): Ling-3.2 checks greedy ids plus sorted top-20 log-probabilities within 1e-3, and NemoChonk greedy ids plus top log-probability noise, against llama.cpp recordings in `rust/engine/testdata/`; no transformers fixture exists for either (no `nemochonk` class, no Ling-3.2 fixture builder entry), so rule 2 has no reference. llama.cpp's converter knows both (`conversion/bailingmoe3.py`, `conversion/nemochonk.py`). |
| dots1 | 1.5e-6 | 1.4e-6 | measured by token id at prompt lengths 1/2/4/12/40, batch and token by token, on tiny checkpoints at released shapes (`scripts/hf_golden.py`, `scripts/gguf_audit.py`); direct safetensors loads of the same fixtures are committed under `rust/engine/testdata/<arch>_tiny` and checked by `moe_family_fixtures_match_transformers_by_token_id`. |
| ernie4_5moe | 1.1e-6 | 9.5e-7 | same measurement as dots1. |
| exaone-moe | 1.5e-6 | 1.2e-6 | same measurement as dots1. |
| llama4 | 1.4e-6 | 1.4e-6 | same measurement as dots1; the 128-expert Maverick shape (no QK norm) is committed alongside under `llama4-maverick` and checked the same way. |
| phimoe | 1.2e-6 | 1.7e-6 | same measurement as dots1. llama.cpp's graph routes with softmax and renormalisation where the reference SparseMixer masks by a thresholded score and does not renormalise, so llama.cpp vs transformers is 1.6 there; each file follows its own writer's rule in fLLM (own files keep SparseMixer via the stored gating key), so both rules hold. |
| hunyuan-moe | 1.6e-5 | 1.6e-5 | rule 1 measured on a released-proportion fixture converted with llama.cpp's converter (with a tokenizer object carrying `mergeable_ranks`, which transformers 5.27 no longer provides, `conversion/hunyuan.py:35`); llama.cpp vs transformers on that file is 9.0e-6. Rule 2 measured on the converted file and directly from safetensors (same numbers). |
| xverse_moe | not measured | ≤ 2e-6 | llama.cpp has no Xverse-MoE converter or graph in this checkout (the dense `xverse` converter cannot map `mlp.experts.*` tensors), so rule 1 has no reference; rule 2 is against an independent torch reimplementation of the authors' `modeling_xverse.py` in `scripts/hf_golden.py` (softmax routing, renormalised top-k, ungated shared expert), measured on the converted file and directly from safetensors. |
| nemotron_h | not measured | not measured | llama.cpp's converter writes a file its own loader refuses for the tiny shape, and its converter cannot map the dense `mlp` block's tensors (`Can not map tensor 'backbone.layers.4.mixer.A_log'`). Released checkpoints of this family do not hit the shape mismatch. |
| lfm2_moe, recurrent_gemma, rwkv6, rwkv7, xlstm, zamba2, zaya | not measured | not measured | llama.cpp's converter has no class for the family (`Model <X> is not supported` from `convert_hf_to_gguf.py`), or the tiny fixture lacks a file it requires (zaya: Llama BPE tokenizer files; rwkv6/7: `rwkv_vocab_v20230424.txt`). The loader side is covered by the rotary table proofs in `rust/checkpoint/src/gguf_layout.rs`. |

Real-weight spot checks for these seven families. Tokenisation with the released tokenizers: five texts (German with umlauts, code, emoji, several spaces, and a chat-templated prompt) tokenise identically in fLLM and transformers for dots1, ERNIE 4.5 MoE, EXAONE-MoE, Hunyuan MoE and Llama 4 (all six texts equal); PhiMoE matches except the newline after a special token in the chat text (the `rstrip` added-token flag, now implemented); XVERSE-MoE's released `tokenizer.json` (legacy Metaspace form) loads and matches the old-`tokenizers` semantics after translation on read. Greedy text on real weights: ERNIE 4.5 21B, first two blocks with the real config and tokenizer — in F32 against transformers the full last logit row differs by 0.008–0.026 with the same argmax on all five texts (converted to an F32 GGUF the same comparison is 2.9e-06–4.9e-05, so the residual is bf16 compute rounding, not a formula difference); 32-to-64 greedy tokens match transformers on all five texts. Hunyuan first MoE block (real weights, bf16 reference): argmax agrees, full-row difference 0.46 (bf16 rounding; formulas are covered by the fixtures). Dots1 and XVERSE-MoE first blocks run in fLLM (finite logits, argmax recorded); their authors' code does not run under transformers 5.27.1 without patches that change its cache/rope handling (the patched copy produces non-finite rows for XVERSE-MoE and Phi-tiny-MoE), so no trustworthy reference row exists for them. Phi-tiny-MoE-instruct (7.5 GB bf16, the family's most-downloaded file) loads and converts in fLLM; its authors' `modeling_slimmoe.py` likewise does not run under transformers 5.27.1 (removed cache/import APIs), so the full-model comparison could not be made. The four tiny-random checkpoints written by the real classes (optimum-intel Phi-3.5-MoE and Llama 4, huggingface-mic ERNIE, yujiepan ERNIE) load in fLLM and match transformers' full logits to bf16 rounding (max 0.0016, argmax equal). Every released variant config of these families (found by Hub `filter=<model_type>` searches, including open copies of the gated Llama 4 Scout/Maverick) is accepted by the plan with its deciding values asserted in `released_moe_configs_plan`.
| lfm2moe, nemotron_h_moe, jamba | ≤ 2.3e-6 | ≤ 2.3e-6 | Measured 2026-12-27 on tiny fixtures (prompt lengths 1/2/4/12/40, batch and token-by-token): lfm2moe rule 1 ≤ 2.3e-6, nemotron_h_moe ≤ 1.9e-6, jamba ≤ 1.5e-6; llama.cpp vs transformers ≤ 2e-6 for all three. Permanent fixtures `lfm2moe-f32.gguf` and `nemotron_h_moe-f32.gguf` (recorded llama.cpp logits in `llama-logits.json`); jamba's fixture exceeds the size budget, so its row rests on the recorded audit above. Three missing-key defaults were repaired for these files (sigmoid gating for Nemotron-H, renormalised expert weights for LFM2-MoE, model RMS eps for Jamba dt/B/C norms); each is shown red in the permanent fixtures when broken. |
| gpt_neo, gptj, opt, persimmon, diffllama | no converter | direct ≤ 6.6e-7 (see below) | llama.cpp's converter has no class for the family (`Model GPTNeoForCausalLM is not supported`, likewise GPTJForCausalLM, OPTForCausalLM, PersimmonForCausalLM, DiffLlamaForCausalLM from `convert_hf_to_gguf.py`) and its graphs for `gptj` carry no rotary at all (`llama-model.cpp` lists `LLM_ARCH_GPTJ` under the no-RoPE architectures), so rule 1 does not apply. Rule 2 was measured on the committed scaled fixtures (48 wide, 6 heads, weights x3, random norm weights and biases; GPT-Neo window 4 with alternating global/local layers, GPT-J rotary_dim 8 of 12, one gelu and one post-norm OPT): direct safetensors against transformers at prompt lengths 1, 2, 4, 12 and 40, batch and token by token: GPT-Neo 5.4e-7, GPT-J 5.2e-7, OPT 6.0e-7 (pre-norm) / 1.2e-7 (post-norm) / 6.0e-7 (gelu), Persimmon 6.6e-7, DiffLlama 4.2e-7; the same rows from this converter's GGUF file agree within the same bounds. Real checkpoints (32 greedy tokens, four texts, equal transformers unless noted): EleutherAI/gpt-neo-125m (also full 32/32 on the repetition text), facebook/opt-125m, facebook/opt-350m, facebook/opt-1.3b (stops at its own `</s>` on one text), facebook/galactica-125m (gelu = erf; full logits within 8e-3). Full prompt logits against transformers float32, whole last row: opt-350m 0.013 direct F16 storage (span 50) but 6.7e-5 from an F32 GGUF file — layer-by-layer the first divergence is layer 0's FFN linears, where the F16 float kernels round activations to F16 (an f64 recompute with F16-rounded activations reproduces the engine output; attention matches at 1.9e-5 given the exact input stream); opt-1.3b 0.0071 (span 23). First layers with real released weights (ranged reads of the .bin files, 1-layer checkpoints, whole last row): GPT-J-6B 2.8e-5 (span 20), Persimmon-8B 0.047 in bf16 storage (span 54) and 4.6e-5 in F32 storage, MPT-7B 0.112 bf16 / 5.3e-5 F32 (span 39), Replit v1.5-3B grouped 0.124 bf16 (span 34) / 1.2e-4 F32; top-1 token equal in all four. DiffLlama-1B whole model: 0.43 in bf16 storage (span 80) and 0.0011 in F32 storage (1.0e-5 of the largest logit), batch and stepped, top-1 equal; differential-attention semantics verified stage by stage against the transformers source. |
| mpt | 5.3e-4 (40 tokens; batch ≤ 2.1e-5 at 12) | 7.7e-7 | llama.cpp's converter (`conversion/mpt.py`, registered as `MPTForCausalLM`) writes `attention.max_alibi_bias` only. With the released-shape fixture (no `kv_n_heads`) fLLM on its file tracks llama.cpp to 4.6e-6 (1 token), 3.8e-6 (2), 4.1e-4 (4) and 2.0e-5 (12) and 5.3e-4 (40): the residual is the F16 GELU table boundary effect named for gpt2/falcon above (llama.cpp's MPT graph runs the tanh GELU through `GGML_GELU_FP16`; the reference model uses erf). llama.cpp against transformers on the same file is 1.77 (40 tokens) for two measured reasons, neither of them the slope recipe (the BLOOM and MPT recipes agree to 1e-15 for 1 to 256 heads at bias 8 and 6, checked numerically): the fixture config named `alibi_bias_max` 6, which llama.cpp's converter writes and its graph uses, while transformers' `MptAttention` never passes the config value and always builds bias 8; and the fixture's `kv_n_heads` 3 is ignored by transformers' class (it always builds a 3*hidden fused projection) while llama.cpp's graph reads the fused tensor as `n_embd + 2*n_embd_gqa`. Released grouped models (replit/replit-code-v1_5-3b: `attn_type` grouped_query_attention, `kv_n_heads` 8 of 24 heads) store the grouped width, and the authors' `attention.py` repeats K/V per group; the converter now takes the kv head count from the config when the `Wqkv` shape agrees with it, from the full width when the tensor has 3*hidden rows, and refuses other shapes by name, and the ALiBi bias from the config (the authors' value, not transformers'). Measured against the authors' code on a scaled grouped fixture and on the released shapes. A committed llama.cpp-converted MPT file is in `tests/fixtures/llama-cpp/` (rule 1 in `llama_cpp_fixtures`). |
| bitnet | measured on the packed file separately (see the BitNet rows above) | 2.3e-5 (transformers-shaped fixture); 7.2e-7 at length 12 against the 1bitLLM authors' code (original names, recorded from the reloaded checkpoint like every other fixture) | llama.cpp's converter (`conversion/bitnet.py`) registers `BitnetForCausalLM`/`BitNetForCausalLM` and maps the original sub-norm names (`self_attn.inner_attn_ln`, `mlp.ffn_layernorm`, gguf-py tensor_mapping.py) and folds its `weight_quant` (ternary per tensor) into the stored weights. fLLM now does the same for original 1bitLLM checkpoints (dense weights, `weight_bits`/`input_bits` in the config): sub-norm names map to the sub-norm slots, the ternary quantize is folded in at conversion, and the authors' 8-bit per-token activation quantization is applied to every BitLinear input (flagged in the file). The permanent fixture `bitnet_orig` is held to the same 1e-4 limit as the other families. The packed-ternary reader (`quant_method: bitnet`) is measured separately (see the BitNet rows above) and does not round activations. |
| baichuan | 6e-7 | 1.4e-6 | llama.cpp's loader enables rotary positions only for the released 7B shape (32 layers) and ALiBi only for the 13B shape (40 layers, slopes from `f_max_alibi_bias = 8` through `fllm_checkpoint::alibi_slopes`); any other layer count of a llama.cpp file gets neither. fLLM mirrors that for llama.cpp files (`baichuan_llama_cpp_files_follow_the_released_layer_counts`); files of this converter and direct loads name the variant explicitly (`baichuan.attention.alibi_slopes`, `baichuan.rope.layer_flags`). The CI fixture is the 32-layer released shape (`baichuan-f32.gguf`, 389 KB) |
| cwm, helium, hyperclovax, ministral, nanochat, vaultgemma | not measured (no llama.cpp converter) | cwm 1.5e-6, helium 1.5e-6, hyperclovax 7.5e-7, ministral 1.2e-6, nanochat 9.5e-7, vaultgemma 6.4e-6 | llama.cpp's converter has no class for these families (verified against its `conversion/` tree), so rule 1 has no file to measure. Rule 2 is direct load and this converter's file against transformers (5.27), prompt lengths 1/2/4/12/40, batch and token-by-token; each family also has a permanent recorded-logit fixture in `rust/engine/testdata/<arch>_tiny` (`<arch>_tiny_matches_recorded_logits`, generated by `scripts/hf_golden.py`) and the baichuan M1 variant shares the baichuan row above |
| doge, flex_olmo, jetmoe, olmo_hybrid | not measured | not measured | llama.cpp's converter has no class for the family (`Model <X> is not supported` from `convert_hf_to_gguf.py`), or the tiny fixture lacks a file it requires (jamba/zaya: Llama BPE tokenizer files; rwkv6/7: `rwkv_vocab_v20230424.txt`). The loader side is covered by the rotary table proofs in `rust/checkpoint/src/gguf_layout.rs`. |

The F16 GELU table belongs to llama.cpp's CPU kernel only. Its GPU kernels compute the exact tanh form, and so does fLLM on a GPU,
with the same merged and half-precision kernels for files of both writers.

Regenerating the comparison is `scripts/gguf_audit.py` (needs a llama.cpp checkout and a Python with
torch/transformers for the tiny checkpoints; set `GGUF_AUDIT_LLAMA_CPP`, `GGUF_AUDIT_HFVENV`,
`GGUF_AUDIT_PROBE`, `GGUF_AUDIT_FLLM_BIN` and `GGUF_AUDIT_VERIFY` as documented in the script header):

```
python3 scripts/gguf_audit.py --archs llama qwen3 smollm3 ...
```

It rebuilds each tiny checkpoint with `scripts/hf_golden.py`, converts it with llama.cpp's
`convert_hf_to_gguf.py --outtype f32` and with `fllm-rs convert`, and checks both rules at prompt
lengths 1, 2, 4, 12 and 40: `fllm_on_llama` (fLLM on llama.cpp's file against llama.cpp) and
`fllm_on_own_vs_tf` (fLLM on this converter's file against transformers). A difference between
llama.cpp and transformers is reported with its cause, never used to change this converter. To
re-record the CI fixtures after a deliberate fixture change, run the libllama probe
(`llama_logits2 <file> 4 batch <ids...>`) on each fixture file and rewrite `llama-logits.json` with
the last position's row per prompt.
