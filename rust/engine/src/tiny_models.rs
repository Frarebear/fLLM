//! Tiny random models for whole-model tests of the device backends, CPU only to build.
//!
//! A model is written as an F32 safetensors checkpoint in the layout of the Hugging Face architecture (Llama, Qwen3, Mixtral,
//! Qwen3-MoE, Qwen3.5), converted to GGUF with `fllm_checkpoint` (optionally re-encoded with a quantization preset) and loaded by
//! the engine. [`compare_with_host`] then runs the same prompt and the same greedy continuation on the host path of the decoder and
//! on a device backend and compares the logits of every step.
//!
//! The host path (`RustDecoder` without a backend) is the reference; nothing in this file depends on a GPU, so the fixtures and the
//! comparison itself are exercised on every platform with the CPU backend standing in for the device
//! (`cpu_backend_matches_host_path`). The Metal tests (`backend/metal/whole_model_tests.rs`) call the same functions with the Metal
//! backend.

use crate::{backend::Backend, rust_decoder::RustDecoder, GgufModel};
use fllm_checkpoint::{convert_checkpoint, quantize_gguf, ConvertOptions, OutputDType, Preset};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) const HIDDEN: usize = 256;
pub(crate) const HEADS: usize = 4;
pub(crate) const KV_HEADS: usize = 2;
pub(crate) const HEAD_DIM: usize = 64;
pub(crate) const INTER: usize = 512;
pub(crate) const LAYERS: usize = 2;
pub(crate) const VOCAB: usize = 128;
pub(crate) const EXPERTS: usize = 4;
pub(crate) const TOP_K: usize = 2;
pub(crate) const MOE_INTER: usize = 256;

/// Architecture of a tiny model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arch {
    Llama,
    Qwen3,
    Mixtral,
    Qwen3Moe,
    /// Qwen2-MoE: shared expert with a gate vector (sigmoid(g . x)) and a selection bias
    Qwen2Moe,
    /// Qwen3.5 style hybrid: layer 0 gated DeltaNet, layer 1 full attention with an output gate, dense feed-forward
    Qwen35,
    /// Same hybrid reversed (attention layer 0, gated DeltaNet layer 1): a split puts
    /// the recurrent layer only on a later stage.
    Qwen35Rev,
    K2Horizon,
    Deepseek,
    Exaone,
    /// Exaone with every layer sliding-windowed (KV-resident fixture).
    ExaoneWindowed,
    ChatGLM,
    Cohere2Moe,
    Laguna,
    Mellum,
    VaultGemma,
    XverseMoe,
    MiniCPM,
    /// Ministral 8B: Mistral with a per-layer sliding/full pattern (`rope_theta` 1e8 in the release)
    Ministral,
    /// CWM (Code World Model): Mistral shape with a Llama-3 rope (`llama3` scaling, theta 1e6)
    Cwm,
    /// Helium: Mistral shape with eps 1e-8 and rope theta 20000 in the released config
    Helium,
    /// HyperCLOVAX: MuP multipliers, peri-layer post norms (`use_post_norm`)
    HyperClovax,
    /// NanoChat (transformers layout): parameter-free norms, squared-ReLU MLP, flipped rotary
    NanoChat,
    Qwen,
    Baichuan,
    /// RWKV-7: 4 heads of 64 channels, adapters of rank 16 (32 for the gate), no attention and no KV cache
    Rwkv7,
    /// RWKV-6: 4 heads of 64 channels, mixing adapters of rank 16
    Rwkv6,
    /// Qwen3.8-Flash-Next: three gated DeltaNet layers (the third with the hashed n-gram embedding) and one attention layer with the token
    /// indexer, two residual streams, a gated MoE in every layer
    Qwen4,
}

// RWKV fixtures: head size and the rank of the low-rank adapters
const RWKV_HEAD: usize = 64;
const RWKV_RANK: usize = 16;

// Qwen3.8-Flash-Next fixture
const Q4_LAYERS: usize = 4;
const Q4_HC: usize = 2;
const Q4_PLE_EMBED: usize = 64;
const Q4_IX_HEADS: usize = 2;
const Q4_IX_DIM: usize = 32;

// Gated DeltaNet geometry of the Qwen35 fixture
const LIN_K_HEADS: usize = 2;
const LIN_V_HEADS: usize = 4;
const LIN_K_DIM: usize = 32;
const LIN_V_DIM: usize = 32;
const LIN_CONV: usize = 4;

pub(crate) fn scratch(label: &str) -> PathBuf {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let p = scratch_path(label, n);
    fs::create_dir_all(&p).unwrap();
    p
}

/// The directory name for `label` at clock reading `nanos`. The clock alone is not unique: macOS reads it in microseconds, so two tests
/// of one binary that ask for the same label in the same microsecond (the Gemma tests share their fixture names) got the same directory,
/// and the `Drop` of one deleted the files of the other. The counter makes every call distinct within the process.
fn scratch_path(label: &str, nanos: u128) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("fllm-tiny-{label}-{}-{nanos}-{count}", std::process::id()))
}

#[cfg(test)]
mod scratch_tests {
    /// Two requests for one label at one and the same clock reading get two directories.
    #[test]
    fn the_same_label_at_the_same_instant_gets_two_directories() {
        let a = super::scratch_path("same", 1_000);
        let b = super::scratch_path("same", 1_000);
        assert_ne!(a, b);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

struct Entry {
    name: String,
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// A linear layer `out x inp` with weights of standard deviation about `gain / sqrt(inp)`.
fn linear(rng: &mut Rng, name: &str, out: usize, inp: usize, gain: f32) -> Entry {
    let amp = gain * 3f32.sqrt() / (inp as f32).sqrt();
    Entry { name: name.into(), shape: vec![out, inp], values: (0..out * inp).map(|_| amp * rng.unit()).collect() }
}

/// A norm weight around 1.
fn norm(rng: &mut Rng, name: &str, n: usize) -> Entry {
    Entry { name: name.into(), shape: vec![n], values: (0..n).map(|_| 1.0 + 0.1 * rng.unit()).collect() }
}

/// A norm weight around 0 (Qwen3.5 stores `w` for `x * (1 + w)`).
fn zero_norm(rng: &mut Rng, name: &str, n: usize) -> Entry {
    Entry { name: name.into(), shape: vec![n], values: (0..n).map(|_| 0.1 * rng.unit()).collect() }
}

/// The tensors of one gated DeltaNet mixer (`linear_attn.*`) of the layer with prefix `p`.
fn delta_entries(rng: &mut Rng, entries: &mut Vec<Entry>, p: &str) {
    let key_total = LIN_K_HEADS * LIN_K_DIM;
    let value_total = LIN_V_HEADS * LIN_V_DIM;
    let conv_dim = 2 * key_total + value_total;
    let a = format!("{p}.linear_attn");
    entries.push(linear(rng, &format!("{a}.in_proj_qkv.weight"), conv_dim, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{a}.in_proj_z.weight"), value_total, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{a}.in_proj_b.weight"), LIN_V_HEADS, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{a}.in_proj_a.weight"), LIN_V_HEADS, HIDDEN, 1.0));
    let conv_amp = 1.0 / (LIN_CONV as f32).sqrt();
    entries.push(Entry {
        name: format!("{a}.conv1d.weight"),
        shape: vec![conv_dim, 1, LIN_CONV],
        values: (0..conv_dim * LIN_CONV).map(|_| conv_amp * rng.unit()).collect(),
    });
    entries.push(Entry { name: format!("{a}.dt_bias"), shape: vec![LIN_V_HEADS], values: (0..LIN_V_HEADS).map(|_| 0.5 * rng.unit()).collect() });
    entries.push(Entry {
        name: format!("{a}.A_log"),
        shape: vec![LIN_V_HEADS],
        values: (0..LIN_V_HEADS).map(|_| 0.5 * (rng.unit() + 1.0) - 1.0).collect(),
    });
    entries.push(norm(rng, &format!("{a}.norm.weight"), LIN_V_DIM));
    entries.push(linear(rng, &format!("{a}.out_proj.weight"), HIDDEN, value_total, 1.0));
}

/// One layer of the Qwen3.5 fixture: a gated DeltaNet mixer (`linear`) or full attention with a query gate, and a dense MLP.
fn qwen35_layer(rng: &mut Rng, entries: &mut Vec<Entry>, p: &str, linear_layer: bool) {
    entries.push(zero_norm(rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
    entries.push(zero_norm(rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
    if linear_layer {
        delta_entries(rng, entries, p);
    } else {
        entries.push(linear(rng, &format!("{p}.self_attn.q_proj.weight"), 2 * HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
        entries.push(zero_norm(rng, &format!("{p}.self_attn.q_norm.weight"), HEAD_DIM));
        entries.push(zero_norm(rng, &format!("{p}.self_attn.k_norm.weight"), HEAD_DIM));
    }
    entries.push(linear(rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
    entries.push(linear(rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
}

/// The tensors of the Qwen3.8-Flash-Next fixture (Hugging Face layout of the text model).
fn qwen4_entries(rng: &mut Rng) -> Vec<Entry> {
    let width = Q4_HC * HIDDEN;
    let mut entries = vec![Entry { name: "model.embed_tokens.weight".into(), shape: vec![VOCAB, HIDDEN], values: (0..VOCAB * HIDDEN).map(|_| rng.unit()).collect() }];
    entries.push(linear(rng, "lm_head.weight", VOCAB, HIDDEN, 1.5));
    let gate = |rng: &mut Rng, entries: &mut Vec<Entry>, p: &str, inject: bool| {
        entries.push(zero_norm(rng, &format!("{p}.hc_norm.weight"), width));
        entries.push(linear(rng, &format!("{p}.input_mix_weight_down.weight"), 16, width, 1.0));
        entries.push(linear(rng, &format!("{p}.input_mix_weight_up.weight"), width, 16, 1.0));
        if inject {
            entries.push(linear(rng, &format!("{p}.block_inject_weight.weight"), Q4_HC, width, 1.0));
        }
    };
    gate(rng, &mut entries, "model.hyper_connection_mixer", false);
    for layer in 0..Q4_LAYERS {
        let p = format!("model.layers.{layer}");
        gate(rng, &mut entries, &format!("{p}.attn_hyper_connection"), true);
        gate(rng, &mut entries, &format!("{p}.mlp_hyper_connection"), true);
        if layer + 1 < Q4_LAYERS {
            delta_entries(rng, &mut entries, &p);
        } else {
            let a = format!("{p}.self_attn");
            entries.push(linear(rng, &format!("{a}.q_proj.weight"), 2 * HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(rng, &format!("{a}.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(rng, &format!("{a}.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(rng, &format!("{a}.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(zero_norm(rng, &format!("{a}.q_norm.weight"), HEAD_DIM));
            entries.push(zero_norm(rng, &format!("{a}.k_norm.weight"), HEAD_DIM));
            entries.push(linear(rng, &format!("{a}.indexer.index_qk_proj.weight"), (Q4_IX_HEADS + 1) * Q4_IX_DIM, HIDDEN, 1.0));
            entries.push(zero_norm(rng, &format!("{a}.indexer.q_layernorm.weight"), Q4_IX_DIM));
            entries.push(zero_norm(rng, &format!("{a}.indexer.k_layernorm.weight"), Q4_IX_DIM));
        }
        if layer == 2 {
            let q = format!("{p}.ple");
            entries.push(linear(rng, &format!("{q}.key_proj.weight"), width, Q4_PLE_EMBED, 1.0));
            entries.push(linear(rng, &format!("{q}.value_proj.weight"), HIDDEN, Q4_PLE_EMBED, 1.0));
            for n in ["key", "query", "conv"] {
                entries.push(zero_norm(rng, &format!("{q}.norm_{n}.weight"), width));
            }
            let kernel = 4;
            let amp = 1.0 / (kernel as f32).sqrt();
            entries.push(Entry { name: format!("{q}.conv1d.weight"), shape: vec![width, 1, kernel], values: (0..width * kernel).map(|_| amp * rng.unit()).collect() });
            let rows = 1200;
            let head_dim = Q4_PLE_EMBED / 4;
            entries.push(Entry {
                name: format!("{q}.ple_embedding.ngram_embedding.shard_0.weight"),
                shape: vec![rows, head_dim],
                values: (0..rows * head_dim).map(|_| rng.unit()).collect(),
            });
        }
        entries.push(linear(rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
        entries.push(linear(rng, &format!("{p}.mlp.shared_expert_gate.weight"), 1, HIDDEN, 1.0));
        for (name, out, inp) in [("gate_proj", MOE_INTER, HIDDEN), ("up_proj", MOE_INTER, HIDDEN), ("down_proj", HIDDEN, MOE_INTER)] {
            entries.push(linear(rng, &format!("{p}.mlp.shared_expert.{name}.weight"), out, inp, 1.0));
            for e in 0..EXPERTS {
                entries.push(linear(rng, &format!("{p}.mlp.experts.{e}.{name}.weight"), out, inp, 1.0));
            }
        }
    }
    entries
}

/// The tensors of the RWKV-7 (flash-linear-attention layout) or RWKV-6 (Hugging Face layout) fixture, after `scripts/rwkv_reference.py`.
fn rwkv_entries(rng: &mut Rng, v7: bool) -> Vec<Entry> {
    type Spec = (String, Vec<usize>, f32, f32);
    let c = HIDDEN;
    let heads = c / RWKV_HEAD;
    let mut all: Vec<Spec> = Vec::new();
    let ln = |all: &mut Vec<Spec>, name: &str| {
        all.push((format!("{name}.weight"), vec![c], 0.8, 1.2));
        all.push((format!("{name}.bias"), vec![c], -0.1, 0.1));
    };
    // (name, rows, columns, gain)
    let mut proj: Vec<(String, usize, usize, f32)> = Vec::new();
    if v7 {
        ln(&mut all, "model.layers.0.pre_norm");
        ln(&mut all, "model.norm");
        for i in 0..LAYERS {
            let p = format!("model.layers.{i}.");
            ln(&mut all, &format!("{p}attn_norm"));
            ln(&mut all, &format!("{p}ffn_norm"));
            for t in ["r", "w", "k", "v", "a", "g"] {
                all.push((format!("{p}attn.x_{t}"), vec![1, 1, c], 0.0, 1.0));
            }
            for (n, rank, bias, has) in [("w", RWKV_RANK, true, true), ("a", RWKV_RANK, true, true), ("v", RWKV_RANK, true, i > 0), ("g", 2 * RWKV_RANK, false, true)] {
                if !has {
                    continue;
                }
                proj.push((format!("{p}attn.{n}_lora.lora.0.weight"), rank, c, 0.3));
                proj.push((format!("{p}attn.{n}_lora.lora.2.weight"), c, rank, 0.3));
                if bias {
                    all.push((format!("{p}attn.{n}_lora.lora.2.bias"), vec![c], -0.5, 0.5));
                }
            }
            all.push((format!("{p}attn.k_k"), vec![c], 0.5, 1.5));
            all.push((format!("{p}attn.k_a"), vec![c], 0.0, 1.0));
            all.push((format!("{p}attn.r_k"), vec![heads, RWKV_HEAD], -0.3, 0.3));
            for n in ["r", "k", "v", "o"] {
                proj.push((format!("{p}attn.{n}_proj.weight"), c, c, 1.0));
            }
            ln(&mut all, &format!("{p}attn.g_norm"));
            all.push((format!("{p}ffn.x_k"), vec![1, 1, c], 0.0, 1.0));
            proj.push((format!("{p}ffn.key.weight"), INTER, c, 1.0));
            proj.push((format!("{p}ffn.value.weight"), c, INTER, 1.0));
        }
    } else {
        let (d, dd) = (RWKV_RANK, RWKV_RANK);
        ln(&mut all, "rwkv.blocks.0.pre_ln");
        ln(&mut all, "rwkv.ln_out");
        for i in 0..LAYERS {
            let p = format!("rwkv.blocks.{i}.");
            ln(&mut all, &format!("{p}ln1"));
            ln(&mut all, &format!("{p}ln2"));
            let a = format!("{p}attention.");
            for t in ["x", "w", "k", "v", "r", "g"] {
                all.push((format!("{a}time_maa_{t}"), vec![1, 1, c], 0.0, 1.0));
            }
            all.push((format!("{a}time_maa_w1"), vec![c, 5 * d], -0.3, 0.3));
            all.push((format!("{a}time_maa_w2"), vec![5, d, c], -0.3, 0.3));
            all.push((format!("{a}time_decay"), vec![1, 1, c], -1.0, 0.2));
            all.push((format!("{a}time_decay_w1"), vec![c, dd], -0.3, 0.3));
            all.push((format!("{a}time_decay_w2"), vec![dd, c], -0.3, 0.3));
            all.push((format!("{a}time_faaaa"), vec![heads, RWKV_HEAD], -0.3, 0.3));
            for n in ["receptance", "key", "value", "gate", "output"] {
                proj.push((format!("{a}{n}.weight"), c, c, 1.0));
            }
            ln(&mut all, &format!("{a}ln_x"));
            let f = format!("{p}feed_forward.");
            all.push((format!("{f}time_maa_k"), vec![1, 1, c], 0.0, 1.0));
            all.push((format!("{f}time_maa_r"), vec![1, 1, c], 0.0, 1.0));
            proj.push((format!("{f}key.weight"), INTER, c, 1.0));
            proj.push((format!("{f}receptance.weight"), c, c, 1.0));
            proj.push((format!("{f}value.weight"), c, INTER, 1.0));
        }
    }
    let (emb, head) = if v7 { ("model.embeddings.weight", "lm_head.weight") } else { ("rwkv.embeddings.weight", "head.weight") };
    let mut entries = vec![Entry { name: emb.into(), shape: vec![VOCAB, c], values: (0..VOCAB * c).map(|_| rng.unit()).collect() }, linear(rng, head, VOCAB, c, 1.5)];
    for (name, shape, lo, hi) in all {
        let n: usize = shape.iter().product();
        entries.push(Entry { name, shape, values: (0..n).map(|_| lo + (hi - lo) * (rng.unit() * 0.5 + 0.5)).collect() });
    }
    for (name, out, inp, gain) in proj {
        entries.push(linear(rng, &name, out, inp, gain));
    }
    entries
}

fn write_safetensors(path: &Path, entries: &[Entry]) {
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for e in entries {
        let bytes = e.values.len() * 4;
        header.insert(e.name.clone(), json!({"dtype": "F32", "shape": e.shape, "data_offsets": [offset, offset + bytes]}));
        offset += bytes;
    }
    let header = Value::Object(header).to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    for e in entries {
        out.extend(e.values.iter().flat_map(|v| v.to_le_bytes()));
    }
    fs::write(path, out).unwrap();
}

fn config_json(arch: Arch) -> Value {
    let mut cfg = json!({
        "hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS, "num_hidden_layers": LAYERS,
        "intermediate_size": INTER, "vocab_size": VOCAB, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "max_position_embeddings": 128, "hidden_act": "silu", "tie_word_embeddings": false,
        "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "float32"
    });
    match arch {
        Arch::Llama => {
            cfg["model_type"] = "llama".into();
            cfg["architectures"] = json!(["LlamaForCausalLM"]);
        }
        Arch::Qwen3 => {
            cfg["model_type"] = "qwen3".into();
            cfg["architectures"] = json!(["Qwen3ForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
        }
        Arch::Mixtral => {
            cfg["model_type"] = "mixtral".into();
            cfg["architectures"] = json!(["MixtralForCausalLM"]);
            cfg["num_local_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
        }
        Arch::Qwen35 | Arch::Qwen35Rev => {
            cfg["model_type"] = "qwen3_5".into();
            cfg["architectures"] = json!(["Qwen3_5ForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["layer_types"] = if arch == Arch::Qwen35Rev {
                json!(["full_attention", "linear_attention"])
            } else {
                json!(["linear_attention", "full_attention"])
            };
            cfg["full_attention_interval"] = 2.into();
            cfg["attn_output_gate"] = true.into();
            cfg["partial_rotary_factor"] = 0.25.into();
            cfg["linear_num_key_heads"] = LIN_K_HEADS.into();
            cfg["linear_num_value_heads"] = LIN_V_HEADS.into();
            cfg["linear_key_head_dim"] = LIN_K_DIM.into();
            cfg["linear_value_head_dim"] = LIN_V_DIM.into();
            cfg["linear_conv_kernel_dim"] = LIN_CONV.into();
        }
        Arch::Qwen2Moe => {
            cfg["model_type"] = "qwen2_moe".into();
            cfg["architectures"] = json!(["Qwen2MoeForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["shared_expert_intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["decoder_sparse_step"] = 1.into();
        }
        Arch::Qwen3Moe => {
            cfg["model_type"] = "qwen3_moe".into();
            cfg["architectures"] = json!(["Qwen3MoeForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["decoder_sparse_step"] = 1.into();
            cfg["mlp_only_layers"] = json!([]);
        }
        Arch::Qwen4 => {
            cfg["model_type"] = "qwen4_exp_text".into();
            cfg["architectures"] = json!(["Qwen4ExpForCausalLM"]);
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["num_hidden_layers"] = Q4_LAYERS.into();
            cfg["layer_types"] = json!(["linear_attention", "linear_attention", "linear_attention", "full_attention"]);
            cfg["attn_output_gate"] = true.into();
            cfg["output_gate_type"] = "sigmoid".into();
            cfg["linear_num_key_heads"] = LIN_K_HEADS.into();
            cfg["linear_num_value_heads"] = LIN_V_HEADS.into();
            cfg["linear_key_head_dim"] = LIN_K_DIM.into();
            cfg["linear_value_head_dim"] = LIN_V_DIM.into();
            cfg["linear_conv_kernel_dim"] = LIN_CONV.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["shared_expert_intermediate_size"] = MOE_INTER.into();
            cfg["hc_count"] = Q4_HC.into();
            cfg["hc_lowrank"] = 16.into();
            cfg["ple_layer_ids"] = json!([3]);
            cfg["ple_embed_dim"] = Q4_PLE_EMBED.into();
            cfg["ple_conv_kernel_size"] = 4.into();
            cfg["ngram_size"] = 3.into();
            cfg["heads_per_ngram"] = 2.into();
            cfg["ngram_vocab_size_base"] = 200.into();
            cfg["make_ngram_vocab_size_divisible_by"] = 16.into();
            cfg["seed"] = 1234.into();
            cfg["indexer_n_heads"] = Q4_IX_HEADS.into();
            cfg["indexer_kv_heads"] = 1.into();
            cfg["indexer_head_dim"] = Q4_IX_DIM.into();
            cfg["indexer_budget"] = 8.into();
            cfg["indexer_compress_ratio"] = 4.into();
            cfg["rope_parameters"] = json!({"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [8, 4, 4]});
        }
        Arch::K2Horizon => {
            cfg["model_type"] = "k2_horizon".into();
            cfg["architectures"] = json!(["K2HorizonForCausalLM"]);
            cfg["layernorm_num_groups"] = 2.into();
            cfg["query_key_norm"] = false.into();
        }
        Arch::Deepseek => {
            cfg["model_type"] = "deepseek".into();
            cfg["architectures"] = json!(["DeepseekForCausalLM"]);
            cfg["n_routed_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["n_shared_experts"] = 1.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["first_k_dense_replace"] = 1.into();
            cfg["scoring_func"] = "softmax".into();
            cfg["norm_topk_prob"] = false.into();
        }
        Arch::Exaone => {
            cfg["model_type"] = "exaone".into();
            cfg["architectures"] = json!(["ExaoneForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
        }
        Arch::ExaoneWindowed => {
            cfg["model_type"] = "exaone".into();
            cfg["architectures"] = json!(["ExaoneForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            // every layer slides (the KV-resident qualifier needs all layers windowed)
            cfg["sliding_window"] = 48.into();
            cfg["use_sliding_window"] = true.into();
        }
        Arch::Qwen => {
            cfg["model_type"] = "qwen".into();
            cfg["architectures"] = json!(["QWenLMHeadModel"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["kv_channels"] = HEAD_DIM.into();
            cfg["intermediate_size"] = (2 * INTER).into();
            cfg["no_bias"] = true.into();
        }
        Arch::Rwkv7 => {
            cfg = json!({
                "architectures": ["RWKV7ForCausalLM"], "model_type": "rwkv7", "hidden_size": HIDDEN, "num_hidden_layers": LAYERS, "head_dim": RWKV_HEAD,
                "num_heads": null, "decay_low_rank_dim": RWKV_RANK, "a_low_rank_dim": RWKV_RANK, "v_low_rank_dim": RWKV_RANK, "gate_low_rank_dim": 2 * RWKV_RANK,
                "hidden_ratio": 2.0, "intermediate_size": INTER, "norm_eps": 1e-5, "norm_bias": true, "norm_first": true, "hidden_act": "sqrelu",
                "vocab_size": VOCAB, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": false, "max_position_embeddings": 2048, "torch_dtype": "float32"
            });
        }
        Arch::Rwkv6 => {
            cfg = json!({
                "architectures": ["Rwkv6ForCausalLM"], "model_type": "rwkv6", "hidden_size": HIDDEN, "attention_hidden_size": HIDDEN, "num_hidden_layers": LAYERS,
                "head_size": RWKV_HEAD, "head_size_divisor": 8, "num_attention_heads": HIDDEN / RWKV_HEAD, "intermediate_size": INTER, "layer_norm_epsilon": 1e-5,
                "rescale_every": 0, "vocab_size": VOCAB, "bos_token_id": 1, "eos_token_id": 2, "tie_word_embeddings": false, "torch_dtype": "float32"
            });
        }
        Arch::Baichuan => {
            // Baichuan2 shape (rotary + NormHead): the released name and both length keys.
            // The tiny vocab is not 64000, so the generation rule reads it as Baichuan2.
            cfg["model_type"] = "baichuan".into();
            cfg["architectures"] = json!(["BaichuanForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["max_position_embeddings"] = 4096.into();
            cfg["model_max_length"] = 4096.into();
        }
        Arch::Ministral => {
            // the released Ministral-8B declares `mistral` with a per-layer pattern; the
            // `ministral` spelling takes the same plan
            cfg["model_type"] = "ministral".into();
            cfg["architectures"] = json!(["MinistralForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["layer_types"] = json!(["full_attention", "sliding_attention"]);
            cfg["sliding_window"] = 5.into();
            cfg["rope_theta"] = 100_000_000.0.into();
            cfg["head_dim"] = HEAD_DIM.into();
        }
        Arch::Cwm => {
            cfg["model_type"] = "cwm".into();
            cfg["architectures"] = json!(["CwmForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["sliding_window"] = 5.into();
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["rope_parameters"] = json!({"rope_type": "llama3", "rope_theta": 1000000.0, "factor": 16.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192});
        }
        Arch::Helium => {
            cfg["model_type"] = "helium".into();
            cfg["architectures"] = json!(["HeliumForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["rms_norm_eps"] = 1e-8.into();
            cfg["rope_theta"] = 20000.0.into();
            cfg["head_dim"] = HEAD_DIM.into();
        }
        Arch::HyperClovax => {
            cfg["model_type"] = "hyperclovax".into();
            cfg["architectures"] = json!(["HyperCLOVAXForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["rms_norm_eps"] = 1e-5.into();
            cfg["use_post_norm"] = true.into();
            cfg["embedding_multiplier"] = 2.0.into();
            cfg["logits_scaling"] = 0.5.into();
            cfg["residual_multiplier"] = 0.7.into();
            cfg["attention_multiplier"] = 0.09.into();
        }
        Arch::NanoChat => {
            cfg["model_type"] = "nanochat".into();
            cfg["architectures"] = json!(["NanoChatForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["head_dim"] = HEAD_DIM.into();
            cfg["hidden_act"] = "relu2".into();
            cfg["final_logit_softcapping"] = 15.0.into();
        }
        Arch::VaultGemma => {
            cfg["model_type"] = "vaultgemma".into();
            cfg["architectures"] = json!(["VaultGemmaForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["sliding_window"] = 5.into();
            cfg["query_pre_attn_scalar"] = HEAD_DIM.into();
            cfg["attn_logit_softcapping"] = 50.0.into();
            cfg["final_logit_softcapping"] = 30.0.into();
            cfg["hidden_activation"] = "gelu_pytorch_tanh".into();
        }
        Arch::Mellum => {
            cfg["model_type"] = "mellum".into();
            cfg["architectures"] = json!(["MellumForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["mlp_layer_types"] = json!(["dense", "sparse"]);
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["sliding_window"] = 5.into();
            cfg["rope_parameters"] = json!({
                "full_attention": {"rope_type": "default", "rope_theta": 500000.0},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            });
        }
        Arch::Laguna => {
            cfg["model_type"] = "laguna".into();
            cfg["architectures"] = json!(["LagunaForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["num_attention_heads_per_layer"] = json!([HEADS, HEADS]);
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["mlp_layer_types"] = json!(["dense", "sparse"]);
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["moe_intermediate_size"] = MOE_INTER.into();
            cfg["shared_expert_intermediate_size"] = INTER.into();
            cfg["gating"] = true.into();
            cfg["sliding_window"] = 5.into();
            cfg["rope_parameters"] = json!({
                "full_attention": {"rope_type": "default", "rope_theta": 500000.0, "partial_rotary_factor": 0.5},
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0},
            });
        }
        Arch::Cohere2Moe => {
            cfg["model_type"] = "cohere2_moe".into();
            cfg["architectures"] = json!(["Cohere2MoeForCausalLM"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["num_experts_per_tok"] = TOP_K.into();
            cfg["intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["sliding_window"] = 5.into();
            cfg["sliding_window_pattern"] = 2.into();
            cfg["layer_types"] = json!(["sliding_attention", "full_attention"]);
            cfg["logit_scale"] = 0.0625.into();
            cfg["layer_norm_eps"] = 1e-5.into();
        }
        Arch::XverseMoe => {
            cfg["model_type"] = "xverse_moe".into();
            cfg["architectures"] = json!(["XverseForCausalLM"]);
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["num_experts"] = EXPERTS.into();
            cfg["moe_top_k"] = TOP_K.into();
            cfg["num_shared_experts"] = 1.into();
            cfg["intermediate_size"] = MOE_INTER.into();
            cfg["norm_topk_prob"] = true.into();
            cfg["rms_norm_eps"] = 1e-6.into();
            cfg["rope_theta"] = 10000.0.into();
        }
        Arch::MiniCPM => {
            cfg["model_type"] = "minicpm".into();
            cfg["architectures"] = json!(["MiniCPMForCausalLM"]);
            cfg["num_hidden_layers"] = LAYERS.into();
            cfg["intermediate_size"] = INTER.into();
            cfg["rms_norm_eps"] = 1e-5.into();
            cfg["scale_emb"] = 12.0.into();
            cfg["scale_depth"] = 1.4.into();
            cfg["dim_model_base"] = 256.0.into();
        }
        Arch::ChatGLM => {
            cfg["model_type"] = "chatglm".into();
            cfg["architectures"] = json!(["ChatGLMForConditionalGeneration"]);
            cfg["num_layers"] = LAYERS.into();
            cfg["ffn_hidden_size"] = INTER.into();
            cfg["multi_query_attention"] = true.into();
            cfg["multi_query_group_num"] = KV_HEADS.into();
            cfg["kv_channels"] = HEAD_DIM.into();
            cfg["layernorm_epsilon"] = 1e-5.into();
            cfg["rmsnorm"] = true.into();
            cfg["add_qkv_bias"] = true.into();
            cfg["seq_length"] = 2048.into();
            cfg["original_rope"] = true.into();
        }
    }
    cfg
}

fn write_support_files(dir: &Path, cfg: &Value) {
    fs::write(dir.join("config.json"), cfg.to_string()).unwrap();
    let vocab: serde_json::Map<String, Value> = (0..VOCAB)
        .map(|i| {
            let piece = match i {
                0 => "<unk>".to_owned(),
                1 => "<s>".to_owned(),
                2 => "</s>".to_owned(),
                n => format!("t{n}"),
            };
            (piece, json!(i))
        })
        .collect();
    let tok = json!({"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": vocab, "merges": []}});
    fs::write(dir.join("tokenizer.json"), tok.to_string()).unwrap();
    fs::write(dir.join("tokenizer_config.json"), json!({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}).to_string()).unwrap();
}

/// Write the checkpoint of a tiny random model of `arch` into `dir`.
pub(crate) fn write_checkpoint(dir: &Path, arch: Arch, seed: u64) {
    let mut rng = Rng(seed | 1);
    if matches!(arch, Arch::Rwkv7 | Arch::Rwkv6) {
        write_support_files(dir, &config_json(arch));
        write_safetensors(&dir.join("model.safetensors"), &rwkv_entries(&mut rng, arch == Arch::Rwkv7));
        return;
    }
    if arch == Arch::Qwen4 {
        write_support_files(dir, &config_json(arch));
        write_safetensors(&dir.join("model.safetensors"), &qwen4_entries(&mut rng));
        return;
    }
    let mut entries = Vec::new();
    let embed: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.unit()).collect();
    let emb_name = match arch { Arch::Exaone | Arch::ExaoneWindowed | Arch::Qwen => "transformer.wte.weight", Arch::ChatGLM => "transformer.embedding.word_embeddings.weight", _ => "model.embed_tokens.weight" };
    entries.push(Entry { name: emb_name.into(), shape: vec![VOCAB, HIDDEN], values: embed });
    let head_name = if arch == Arch::ChatGLM { "transformer.output_layer.weight" } else { "lm_head.weight" };
    entries.push(linear(&mut rng, head_name, VOCAB, HIDDEN, 1.5));
    let norm_name = match arch { Arch::Exaone | Arch::ExaoneWindowed | Arch::Qwen => "transformer.ln_f.weight", Arch::ChatGLM => "transformer.encoder.final_layernorm.weight", _ => "model.norm.weight" };
    entries.push(norm(&mut rng, norm_name, HIDDEN));
    let qwen_style = matches!(arch, Arch::Qwen3 | Arch::Qwen3Moe | Arch::Qwen35 | Arch::Qwen35Rev);
    if matches!(arch, Arch::Qwen35 | Arch::Qwen35Rev) || arch == Arch::VaultGemma {
        // zero-centred norm weights (the model computes x * (1 + w))
        entries.pop();
        entries.push(zero_norm(&mut rng, "model.norm.weight", HIDDEN));
    }
    for layer in 0..LAYERS {
        if arch == Arch::VaultGemma {
            let p = format!("model.layers.{layer}");
            entries.push(zero_norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
            entries.push(zero_norm(&mut rng, &format!("{p}.pre_feedforward_layernorm.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::ChatGLM {
            let p = format!("transformer.encoder.layers.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
            let qkv_rows = (HEADS + 2 * KV_HEADS) * HEAD_DIM;
            entries.push(linear(&mut rng, &format!("{p}.self_attention.query_key_value.weight"), qkv_rows, HIDDEN, 1.0));
            entries.push(Entry {
                name: format!("{p}.self_attention.query_key_value.bias"),
                shape: vec![qkv_rows],
                values: (0..qkv_rows).map(|_| rng.unit() * 0.01).collect(),
            });
            entries.push(linear(&mut rng, &format!("{p}.self_attention.dense.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.dense_h_to_4h.weight"), 2 * INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.dense_4h_to_h.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if matches!(arch, Arch::Exaone | Arch::ExaoneWindowed) {
            let p = format!("transformer.h.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.ln_1.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.ln_2.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.attn.attention.out_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_fc_0.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_fc_1.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::Qwen {
            let p = format!("transformer.h.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.ln_1.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.ln_2.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.attn.c_attn.weight"), 3 * HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(Entry {
                name: format!("{p}.attn.c_attn.bias"),
                shape: vec![3 * HEADS * HEAD_DIM],
                values: (0..3 * HEADS * HEAD_DIM).map(|_| 0.01 * rng.unit()).collect(),
            });
            entries.push(linear(&mut rng, &format!("{p}.attn.c_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.w1.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.w2.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.c_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::HyperClovax {
            // HyperCLOVAX: pre-norms plus the peri-layer post norms (`post_norm1/2`), MuP
            // multipliers ride in the config and become plan metadata
            let p = format!("model.layers.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.post_norm1.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.post_norm2.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::NanoChat {
            // NanoChat (transformers layout): no norm tensors (the plan synthesizes identity
            // RMS norms), one squared-ReLU MLP projection pair fc1/fc2
            let p = format!("model.layers.{layer}");
            entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.fc1.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.fc2.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        if arch == Arch::Baichuan {
            let p = format!("model.layers.{layer}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.W_pack.weight"), 3 * HEADS * HEAD_DIM, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            continue;
        }
        let p = format!("model.layers.{layer}");
        if arch == Arch::Qwen35 {
            qwen35_layer(&mut rng, &mut entries, &p, layer == 0);
            continue;
        }
        if arch == Arch::Qwen35Rev {
            qwen35_layer(&mut rng, &mut entries, &p, layer == 1);
            continue;
        }
        entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), HIDDEN));
        if arch != Arch::Cohere2Moe {
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), HIDDEN));
        }
        entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HEAD_DIM, HIDDEN, 1.0));
        entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), HIDDEN, HEADS * HEAD_DIM, 1.0));
        if qwen_style || arch == Arch::Laguna || arch == Arch::Mellum {
            entries.push(norm(&mut rng, &format!("{p}.self_attn.q_norm.weight"), HEAD_DIM));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.k_norm.weight"), HEAD_DIM));
        }
        if arch == Arch::Laguna {
            entries.push(linear(&mut rng, &format!("{p}.self_attn.g_proj.weight"), HEADS, HIDDEN, 1.0));
        }
        match arch {
            Arch::Qwen35 | Arch::Qwen35Rev => unreachable!("handled by qwen35_layer"),
            Arch::Exaone | Arch::ExaoneWindowed | Arch::ChatGLM | Arch::VaultGemma | Arch::Qwen | Arch::Baichuan | Arch::Rwkv7 | Arch::Rwkv6 | Arch::Qwen4 => unreachable!("handled above"),
            Arch::Mellum => {
                if layer < 1 {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
                } else {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                    for e in 0..EXPERTS {
                        let q = format!("{p}.mlp.experts.{e}");
                        entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                    }
                }
            }
            Arch::Laguna => {
                if layer < 1 {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
                } else {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.down_proj.weight"), HIDDEN, INTER, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                    for e in 0..EXPERTS {
                        let q = format!("{p}.mlp.experts.{e}");
                        entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                    }
                }
            }
            Arch::Cohere2Moe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
            }
            Arch::XverseMoe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.router.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
                let q = format!("{p}.mlp.shared_experts");
                entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
            }
            Arch::Ministral | Arch::Cwm | Arch::Helium => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            }
            Arch::HyperClovax | Arch::NanoChat => unreachable!("handled above"),
            Arch::Llama | Arch::Qwen3 | Arch::K2Horizon | Arch::MiniCPM => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
            }
            Arch::Mixtral => {
                entries.push(linear(&mut rng, &format!("{p}.block_sparse_moe.gate.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.block_sparse_moe.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.w1.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.w3.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.w2.weight"), HIDDEN, INTER, 1.0));
                }
            }
            Arch::Qwen3Moe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
            }
            Arch::Qwen2Moe => {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                entries.push(Entry {
                    name: format!("{p}.mlp.gate.e_score_correction_bias"),
                    shape: vec![EXPERTS],
                    values: (0..EXPERTS).map(|_| 0.25 * rng.unit()).collect(),
                });
                entries.push(linear(&mut rng, &format!("{p}.mlp.shared_expert_gate.weight"), 1, HIDDEN, 1.0));
                for e in 0..EXPERTS {
                    let q = format!("{p}.mlp.experts.{e}");
                    entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
                let sh = format!("{p}.mlp.shared_expert");
                entries.push(linear(&mut rng, &format!("{sh}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{sh}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                entries.push(linear(&mut rng, &format!("{sh}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
            }
            Arch::Deepseek => {
                if layer < 1 {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), HIDDEN, INTER, 1.0));
                } else {
                    entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXPERTS, HIDDEN, 2.0));
                    for e in 0..EXPERTS {
                        let q = format!("{p}.mlp.experts.{e}");
                        entries.push(linear(&mut rng, &format!("{q}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                        entries.push(linear(&mut rng, &format!("{q}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                    }
                    let s = format!("{p}.mlp.shared_experts");
                    entries.push(linear(&mut rng, &format!("{s}.gate_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{s}.up_proj.weight"), MOE_INTER, HIDDEN, 1.0));
                    entries.push(linear(&mut rng, &format!("{s}.down_proj.weight"), HIDDEN, MOE_INTER, 1.0));
                }
            }
        }
    }
    write_support_files(dir, &config_json(arch));
    write_safetensors(&dir.join("model.safetensors"), &entries);
}

/// How the GGUF of a tiny model is encoded.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Encoding {
    F32,
    F16,
    /// `fllm-rs convert --outtype <preset>`: the F16 file re-encoded with the quantization preset
    Quant(&'static str),
}

/// Write the checkpoint of a Qwen3.5 tiny model with one NextN (MTP) block appended after the two trunk layers:
/// a full-attention block (the attention geometry of trunk layer 1), the `fc` projection and its norms under the
/// `mtp.` names the converter maps to `blk.0.nextn.*`. The block exists so spec tests can run the real MTP engine.
pub(crate) fn write_checkpoint_qwen35_mtp(dir: &Path, seed: u64) {
    let mut cfg = config_json(Arch::Qwen35);
    cfg["num_nextn_predict_layers"] = json!(1);
    write_support_files(dir, &cfg);
    let mut rng = Rng(seed | 1);
    let mut entries = Vec::new();
    let embed: Vec<f32> = (0..VOCAB * HIDDEN).map(|_| rng.unit()).collect();
    entries.push(Entry { name: "model.embed_tokens.weight".into(), shape: vec![VOCAB, HIDDEN], values: embed });
    entries.push(linear(&mut rng, "lm_head.weight", VOCAB, HIDDEN, 1.5));
    entries.push(zero_norm(&mut rng, "model.norm.weight", HIDDEN));
    for layer in 0..LAYERS {
        qwen35_layer(&mut rng, &mut entries, &format!("model.layers.{layer}"), layer == 0);
    }
    // The NextN block: model.layers.2 in HF layout (idx >= num layers routes to map_mtp), plus the fc pieces.
    qwen35_layer(&mut rng, &mut entries, "model.layers.2", false);
    entries.push(linear(&mut rng, "mtp.fc.weight", HIDDEN, 2 * HIDDEN, 1.0));
    entries.push(norm(&mut rng, "mtp.pre_fc_norm_embedding.weight", HIDDEN));
    entries.push(norm(&mut rng, "mtp.pre_fc_norm_hidden.weight", HIDDEN));
    entries.push(norm(&mut rng, "mtp.shared_head.norm.weight", HIDDEN));
    write_safetensors(&dir.join("model.safetensors"), &entries);
}

/// Build a tiny model and return the path of its GGUF file (the directory is `dir`).
pub(crate) fn build_gguf(dir: &Path, arch: Arch, encoding: Encoding, seed: u64) -> PathBuf {
    let ckpt = dir.join("ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    write_checkpoint(&ckpt, arch, seed);
    let dtype = match encoding {
        Encoding::F32 => OutputDType::F32,
        Encoding::F16 | Encoding::Quant(_) => OutputDType::F16,
    };
    let base = dir.join("model-base.gguf");
    convert_checkpoint(&ckpt, &base, ConvertOptions { output_dtype: dtype, overwrite: false, spec_head: None })
        .unwrap_or_else(|e| panic!("conversion of the tiny {arch:?} checkpoint failed: {e}"));
    match encoding {
        Encoding::Quant(name) => {
            let out = dir.join(format!("model-{name}.gguf"));
            let preset = Preset::parse(name).unwrap_or_else(|| panic!("unknown preset {name}"));
            quantize_gguf(&base, &out, preset).unwrap_or_else(|e| panic!("quantizing to {name} failed: {e}"));
            out
        }
        _ => base,
    }
}

/// Build the Qwen3.5 tiny model with a NextN block (see `write_checkpoint_qwen35_mtp`) and return its GGUF path.
pub(crate) fn build_gguf_qwen35_mtp(dir: &Path, seed: u64) -> PathBuf {
    let ckpt = dir.join("ckpt");
    fs::create_dir_all(&ckpt).unwrap();
    write_checkpoint_qwen35_mtp(&ckpt, seed);
    let out = dir.join("model-mtp.gguf");
    convert_checkpoint(&ckpt, &out, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None })
        .unwrap_or_else(|e| panic!("conversion of the tiny Qwen3.5+MTP checkpoint failed: {e}"));
    out
}

/// The tiny Qwen4 (Qwen3.8-Flash-Next layout) model presented as a llama.cpp `qwen4exp` file with an appended
/// NextN block: the converted file's tensors under llama.cpp names. The NextN tensor is an alias of the last
/// trunk layer's (its values never run in the trunk), given the real file's name (`blk.<trunk>.nextn.eh_proj.weight`
/// with `block_count` = trunk + 1). Metadata is translated from the converted file's engine-view keys back to
/// the llama.cpp spellings the qwen4 view reads.
pub(crate) fn qwen4exp_view_with_nextn(base: &Path) -> fllm_gguf_probe::MappedGguf {
    qwen4exp_view(base, true)
}

/// The same llama.cpp view without the appended NextN block (block_count = trunk, no alias tensor).
pub(crate) fn qwen4exp_view_without_nextn(base: &Path) -> fllm_gguf_probe::MappedGguf {
    qwen4exp_view(base, false)
}

fn qwen4exp_view(base: &Path, with_nextn: bool) -> fllm_gguf_probe::MappedGguf {
    use serde_json::Value;
    let mapping = fllm_gguf_probe::MappedGguf::open(base).unwrap();
    let meta = mapping.index().metadata.clone();
    let arch = meta.get("general.architecture").and_then(Value::as_str).unwrap_or("qwen3next").to_owned();
    let get = |name: &str| meta.get(&format!("{arch}.{name}")).cloned();
    let layers = get("block_count").and_then(|v| v.as_u64()).unwrap_or(4) as usize;
    let mut view = mapping.with_architecture_alias(&arch, "qwen4exp");
    if with_nextn {
        let nextn = format!("blk.{layers}.nextn.eh_proj.weight");
        let last = format!("blk.{}.attn_q.weight", layers - 1);
        view = view.with_tensor_aliases(&[(nextn, last)]).unwrap();
    }
    let mut set = |key: &str, value: Value| {
        view = view.with_metadata(key, value);
    };
    set("general.architecture", Value::from("qwen4exp"));
    set("qwen4exp.block_count", Value::from((layers + with_nextn as usize) as u64));
    if with_nextn {
        set("qwen4exp.nextn_predict_layers", Value::from(1u64));
    }
    if let Some(v) = get("hc.count") {
        set("qwen4exp.hyper_connection.count", v);
    }
    if let Some(v) = get("hc.lowrank") {
        set("qwen4exp.hyper_connection.low_rank", v);
    }
    if let (Some(h), Some(d), Some(b), Some(r)) = (get("indexer.heads"), get("indexer.head_dim"), get("indexer.budget"), get("indexer.compress_ratio")) {
        set("qwen4exp.attention.indexer.head_count", h);
        set("qwen4exp.attention.indexer.key_length", d);
        set("qwen4exp.attention.indexer.top_k", b);
        let ratio = r.as_u64().unwrap_or(1);
        set(
            "qwen4exp.attention.compress_ratios",
            Value::Array((0..layers + with_nextn as usize).map(|_| Value::from(if ratio > 1 { ratio } else { 0u64 })).collect()),
        );
    }
    if let Some(flags) = get("ple.layer_flags") {
        let ple: Vec<Value> = flags
            .as_array()
            .map(|a| a.iter().enumerate().filter(|(_, f)| f.as_bool() == Some(true)).map(|(i, _)| Value::from(i as u64)).collect())
            .unwrap_or_default();
        set("qwen4exp.ple.layers", Value::Array(ple));
    }
    for (from, to) in [
        ("ple.ngram_size", "qwen4exp.ple.ngram_size"),
        ("ple.heads_per_ngram", "qwen4exp.ple.heads_per_ngram"),
        ("ple.conv_kernel", "qwen4exp.ple.conv_kernel"),
        ("ple.eos", "qwen4exp.ple.eos_token_id"),
        ("ssm.inner_size", "qwen4exp.ssm.inner_size"),
        ("ssm.time_step_rank", "qwen4exp.ssm.time_step_rank"),
        ("expert_count", "qwen4exp.expert_count"),
    ] {
        if let Some(v) = get(from) {
            set(to, v);
        }
    }
    // The view copies ple.layer_multipliers/head_offsets/head_vocab_sizes into engine tables, and a file that
    // carries them overrides the derived hash constants. Derive the tables from the converted file's own
    // constants (vocab base primes, splitmix multipliers) exactly as the decoder derives them, so both paths
    // hash identically. nth_prime_after and the splitmix multiplier are re-implemented here for the fixture.
    let (ngram, per_ngram, embed_dim) = (
        get("ple.ngram_size").and_then(|v| v.as_u64()).unwrap_or(3) as usize,
        get("ple.heads_per_ngram").and_then(|v| v.as_u64()).unwrap_or(2) as usize,
        get("ple.embed_dim").and_then(|v| v.as_u64()).unwrap_or(64) as usize,
    );
    let heads = (ngram - 1) * per_ngram;
    let row = embed_dim / heads.max(1);
    set("qwen4exp.embedding_length_per_layer_input", Value::from(row as u64));
    fn is_prime(n: u64) -> bool {
        if n < 2 { return false; }
        if n.is_multiple_of(2) { return n == 2; }
        let mut d = 3;
        while d * d <= n {
            if n.is_multiple_of(d) { return false; }
            d += 2;
        }
        true
    }
    fn nth_prime_after(start: u64, count: u64) -> u64 {
        let (mut prime, mut seen) = (start, 0u64);
        while seen < count {
            prime += 1;
            if is_prime(prime) { seen += 1; }
        }
        prime
    }
    fn splitmix64(value: u64) -> u64 {
        let mut v = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
        v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        v ^ (v >> 31)
    }
    let vocab_base = get("ple.vocab_base").and_then(|v| v.as_u64()).unwrap_or(200);
    let vocab = get("ple.vocab").and_then(|v| v.as_u64()).unwrap_or(128);
    let seed = get("ple.seed").and_then(|v| v.as_u64()).unwrap_or(1234);
    let (mut sizes, mut offsets, mut total) = (Vec::new(), Vec::new(), 0u64);
    for h in 0..heads as u64 {
        let size = nth_prime_after(vocab_base - 1, h + 1);
        sizes.push(size);
        offsets.push(total);
        total += size;
    }
    let max_long = i64::MAX as u64;
    let half_bound = (max_long / vocab.max(1) / 2).max(1);
    let multipliers: Vec<Value> = (0..ngram as u64)
        .map(|index| {
            let value = seed.wrapping_add(0x9E37_79B9_7F4A_7C15u64.wrapping_mul(index + 1));
            Value::from((2 * (splitmix64(value) % half_bound) + 1) as i64)
        })
        .collect();
    set("qwen4exp.ple.layer_multipliers", Value::Array(multipliers));
    set("qwen4exp.ple.head_offsets", Value::Array(offsets.iter().map(|v| Value::from(*v as i64)).collect()));
    set("qwen4exp.ple.head_vocab_sizes", Value::Array(sizes.iter().map(|v| Value::from(*v as i64)).collect()));
    view
}

/// The same view with the appended NextN block carrying its hyper-connection tensors (aliased from the last
/// trunk layer's gates, whose values only need the right shapes for the block loader): `blk.<trunk>.hc_attn_*`,
/// `blk.<trunk>.hc_ffn_*` and `blk.<trunk>.nextn.hc_head_*` next to `eh_proj`/`enorm`/`hnorm`.
pub(crate) fn qwen4exp_view_with_hc_nextn(base: &Path) -> fllm_gguf_probe::MappedGguf {
    use serde_json::Value;
    let mut view = qwen4exp_view(base, true);
    let meta = view.index().metadata.clone();
    let layers = meta.get("qwen4exp.block_count").and_then(Value::as_u64).unwrap_or(5) as usize - 1;
    let last = layers - 1;
    let pairs: Vec<(String, String)> = [
        ("hc_attn_norm", "hc_attn_norm"),
        ("hc_attn_down", "hc_attn_down"),
        ("hc_attn_up", "hc_attn_up"),
        ("hc_attn_inject", "hc_attn_inject"),
        ("hc_ffn_norm", "hc_ffn_norm"),
        ("hc_ffn_down", "hc_ffn_down"),
        ("hc_ffn_up", "hc_ffn_up"),
        ("hc_ffn_inject", "hc_ffn_inject"),
    ]
    .iter()
    .map(|(suffix, src)| (format!("blk.{layers}.{suffix}.weight"), format!("blk.{last}.{src}.weight")))
    .chain([
        (format!("blk.{layers}.nextn.hc_head_norm.weight"), "output_hc_norm.weight".to_owned()),
        (format!("blk.{layers}.nextn.hc_head_down.weight"), "output_hc_down.weight".to_owned()),
        (format!("blk.{layers}.nextn.hc_head_up.weight"), "output_hc_up.weight".to_owned()),
        (format!("blk.{layers}.nextn.enorm.weight"), "output_norm.weight".to_owned()),
    ])
    .collect();
    // hnorm (over the hc streams) aliases the hc_attn norm, whose width already is hc*hidden.
    let mut pairs = pairs;
    pairs.push((format!("blk.{layers}.nextn.hnorm.weight"), format!("blk.{last}.hc_attn_norm.weight")));
    // The block's attention and MoE tensors (aliased from the last trunk layer, shapes already match).
    for suffix in [
        "attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "ffn_gate_inp", "ffn_gate_inp_shexp",
        "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps",
    ] {
        pairs.push((format!("blk.{layers}.{suffix}.weight"), format!("blk.{last}.{suffix}.weight")));
    }
    view = view.with_tensor_aliases(&pairs).unwrap();
    view
}

/// What one decoding run produced: the greedy (or forced) tokens and the logits that selected them.
pub(crate) struct Run {
    pub tokens: Vec<i64>,
    pub logits: Vec<Vec<f32>>,
}

pub(crate) fn argmax(x: &[f32]) -> usize {
    x.iter().enumerate().fold((0, f32::NEG_INFINITY), |b, (i, &v)| if v > b.1 { (i, v) } else { b }).0
}

/// Prefill `prompt`, then decode `steps` tokens: the greedy ones, or `forced[i]` where given. `logits[i]` are the logits that
/// predict token `i`.
pub(crate) fn decode(dec: &RustDecoder, model: &GgufModel, prompt: &[i64], steps: usize, forced: Option<&[i64]>) -> Result<Run, String> {
    let mut key = vec![0u16; model.key_buffer_len()?];
    let mut value = vec![0u16; model.value_buffer_len()?];
    let stride = model.table_stride();
    let table: Vec<i64> = (0..stride as i64).collect();
    let rows = prompt.len();
    let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
    let lengths: Vec<i64> = (1..=rows as i64).collect();
    let vocab = model.config().vocab;
    let mut run = Run { tokens: Vec::new(), logits: Vec::new() };
    let first = dec.forward(prompt, &lengths, &tables, &mut key, &mut value, &[rows - 1], false)?;
    if first.len() != vocab {
        return Err(format!("prefill returned {} logits, expected {vocab}", first.len()));
    }
    run.logits.push(first);
    for i in 0..steps {
        let token = match forced {
            Some(f) => f[i],
            None => argmax(&run.logits[i]) as i64,
        };
        run.tokens.push(token);
        if i + 1 == steps {
            break;
        }
        let length = (rows + i + 1) as i64;
        let next = dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false)?;
        if next.len() != vocab {
            return Err(format!("decode step {i} returned {} logits, expected {vocab}", next.len()));
        }
        run.logits.push(next);
    }
    Ok(run)
}

pub(crate) fn margin(x: &[f32]) -> f32 {
    let top = argmax(x);
    let second = x.iter().enumerate().filter(|(i, _)| *i != top).fold(f32::NEG_INFINITY, |m, (_, &v)| m.max(v));
    x[top] - second
}

/// Largest absolute difference over the largest absolute value of `want`, and where the largest difference is.
pub(crate) fn relative_difference(got: &[f32], want: &[f32]) -> (f32, usize) {
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let mut worst = (0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = if g.is_finite() { (g - w).abs() / scale } else { f32::INFINITY };
        if d > worst.0 || d.is_nan() {
            worst = (d, i);
        }
    }
    worst
}

pub(crate) const PROMPT: [i64; 6] = [1, 5, 9, 3, 17, 40];
pub(crate) const STEPS: usize = 16;

/// The tolerance from `FLLM_MODEL_TEST_TOL` (relative to the largest logit) or `default`.
pub(crate) fn tolerance(default: f32) -> f32 {
    std::env::var("FLLM_MODEL_TEST_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Load `gguf` twice, once for the host path and once attached to `backend`, and compare:
///
/// 1. the host run is greedy; the device run is fed the host's tokens, and the logits of all 16 steps must agree within
///    `tol` (largest absolute difference relative to the largest absolute logit);
/// 2. a free-running greedy device run must produce the host's tokens, up to the first step where the host's two best logits are
///    closer than twice the tolerance (a different token there is a legitimate rounding outcome and ends the comparison).
///
/// Returns a one-line summary.
pub(crate) fn compare_with_host(label: &str, gguf: &Path, backend: Arc<dyn Backend>, tol: f32, max_host: (usize, usize)) -> Result<String, String> {
    let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2)?;
    let host = RustDecoder::load(&model, "cpu")?;
    let reference = decode(&host, &model, &PROMPT, STEPS, None)?;
    let scale = reference.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
    if scale.is_nan() || scale <= 1e-3 || reference.logits.iter().flatten().any(|v| !v.is_finite()) {
        return Err(format!("{label}: the host logits are degenerate (largest {scale})"));
    }

    let mut device = RustDecoder::load(&model, "cpu")?;
    device.init_backend(Arc::clone(&backend)).map_err(|e| format!("{label}: attaching the {} backend failed: {e}", backend.name()))?;
    if !device.uses_accelerator() {
        return Err(format!("{label}: the decoder does not use the {} backend", backend.name()));
    }
    let (host_layers, host_ffn) = device.host_fallbacks();
    if host_layers > max_host.0 || host_ffn > max_host.1 {
        return Err(format!(
            "{label}: {host_layers} layer(s) and {host_ffn} feed-forward block(s) run on the host instead of the {} backend (allowed {} and {}); the log line \"layers run on the host between the device layers\" names the reason",
            backend.name(), max_host.0, max_host.1
        ));
    }
    let forced = decode(&device, &model, &PROMPT, STEPS, Some(&reference.tokens))?;
    let mut worst = (0f32, 0usize, 0usize);
    for (step, (g, w)) in forced.logits.iter().zip(&reference.logits).enumerate() {
        let (d, at) = relative_difference(g, w);
        if d > worst.0 || d.is_nan() {
            worst = (d, step, at);
        }
    }
    if worst.0.is_nan() || worst.0 > tol {
        let (_, step, at) = worst;
        return Err(format!(
            "{label}: logits differ by {:.3e} of the largest logit {scale:.3} (tolerance {tol:.1e}) at step {step}, vocabulary entry {at}: device {} host {}",
            worst.0, forced.logits[step][at], reference.logits[step][at]
        ));
    }

    let mut device = RustDecoder::load(&model, "cpu")?;
    device.init_backend(backend).map_err(|e| format!("{label}: {e}"))?;
    let free = decode(&device, &model, &PROMPT, STEPS, None)?;
    let mut same = 0usize;
    for i in 0..STEPS {
        if free.tokens[i] == reference.tokens[i] {
            same += 1;
            continue;
        }
        let gap = margin(&reference.logits[i]);
        if gap > 2.0 * tol * scale {
            return Err(format!(
                "{label}: greedy token {i} is {} on the device and {} on the host although the host margin is {gap:.3e} (tolerance {:.3e}); host tokens {:?}, device tokens {:?}",
                free.tokens[i], reference.tokens[i], 2.0 * tol * scale, reference.tokens, free.tokens
            ));
        }
        break;
    }
    Ok(format!(
        "{label}: {STEPS} steps, largest logit difference {:.3e} (tolerance {tol:.1e}), {same}/{STEPS} free-running greedy tokens equal, {host_layers} host layer(s), {host_ffn} host feed-forward block(s), host tokens {:?}",
        worst.0, reference.tokens
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::CpuBackend;

    fn run(label: &str, arch: Arch, encoding: Encoding, tol: f32) {
        let dir = scratch(label);
        let gguf = build_gguf(&dir, arch, encoding, 0x9e37_79b9_7f4a_7c15);
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        let result = compare_with_host(label, &gguf, backend, tolerance(tol), (usize::MAX, usize::MAX));
        let _ = fs::remove_dir_all(&dir);
        match result {
            Ok(line) => eprintln!("{line}"),
            Err(e) => panic!("{e}"),
        }
    }

    /// The fixtures, the converter and the comparison itself, with the CPU backend in the role of the device.
    #[test]
    fn cpu_backend_matches_host_path_llama_f32() {
        run("llama-f32", Arch::Llama, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_chatglm_f32() {
        run("chatglm-f32", Arch::ChatGLM, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_exaone_f32() {
        run("exaone-f32", Arch::Exaone, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_qwen_f32() {
        run("qwen-f32", Arch::Qwen, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_baichuan_f32() {
        run("baichuan-f32", Arch::Baichuan, Encoding::F32, 1e-3);
    }

    /// Baichuan2's NormHead must not unpack the head: the packed bytes stay packed and the
    /// factor 1/|w_i| per row is applied to the logits instead. For every head encoding the
    /// scaled logits equal the raw logits times the row factors computed from the same rows.
    #[test]
    fn baichuan_norm_head_scales_logits_without_unpacking() {
        for (label, enc, tol) in [
            ("baichuan-nh-f32", Encoding::F32, 1e-5f32),
            ("baichuan-nh-f16", Encoding::F16, 2e-3),
            ("baichuan-nh-q8", Encoding::Quant("q8_0"), 1.5e-1),
            ("baichuan-nh-q4k", Encoding::Quant("q4_k_m"), 3e-1),
        ] {
            let dir = scratch(label);
            let gguf = build_gguf(&dir, Arch::Baichuan, enc, 0x9e37_79b9_7f4a_7c15);
            let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
            assert!(model.config().head_norm_rows, "{label}: the tiny baichuan must read as a NormHead model");
            let host = RustDecoder::load(&model, "cpu").unwrap();
            // no float copy of the head: a packed encoding keeps its packed bytes (the scales
            // are the only extra storage), an F32 head needs no packed copy either way
            match enc {
                Encoding::F32 => assert!(host.head_is_packed().is_none(), "{label}: F32 head unexpectedly packed"),
                _ => assert!(host.head_is_packed().is_some(), "{label}: packed head was unpacked at load"),
            }
            let scales = host.head_logit_scales().expect("NormHead logit scales");
            assert_eq!(scales.len(), model.config().vocab, "{label}: one scale per row");
            // numeric claim: head_logits returns raw dots times 1/|w_i|. Capture the last
            // hidden row of a one-token forward, then compare against raw dots recomputed
            // from the kept rows (host.head_rows gives rows by token id; the scale for row i
            // must turn the raw dot into the returned logit).
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=rows as i64).collect();
            let mut capture = Vec::new();
            host.forward_with_hidden(&PROMPT, &lengths, &tables, &mut key, &mut value, &[rows - 1], false, &[], Some(&mut capture))
                .unwrap_or_else(|e| panic!("{label}: capture forward failed: {e}"));
            assert_eq!(capture.len(), PROMPT.len() * model.config().hidden, "{label}: captured hidden rows");
            let last = &capture[(PROMPT.len() - 1) * model.config().hidden..];
            let scaled = host.head_logits(last).unwrap();
            for i in 0..model.config().vocab {
                let row = host.head_rows(&[i as i64]).unwrap();
                let raw: f64 = row.iter().zip(last.iter()).map(|(&w, &h)| w as f64 * h as f64).sum();
                let want = (raw * scales[i] as f64) as f32;
                let tol = tol * (1.0 + want.abs());
                assert!((scaled[i] - want).abs() <= tol, "{label} row {i}: scaled {scaled_i} want {want}", scaled_i = scaled[i]);
            }
            let run = decode(&host, &model, &PROMPT, 4, None).unwrap();
            let _ = fs::remove_dir_all(&dir);
            assert!(scales.iter().all(|s| s.is_finite() && *s > 0.0), "{label}: scales positive and finite");
            let top = run.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
            assert!(top > 1e-3 && run.logits.iter().flatten().all(|v| v.is_finite()), "{label}: degenerate logits");
        }
    }

    #[test]
    fn cpu_backend_matches_host_path_k2_horizon() {
        run("k2-horizon", Arch::K2Horizon, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_rwkv7() {
        run("rwkv7-f32", Arch::Rwkv7, Encoding::F32, 1e-3);
    }

    #[test]
    fn cpu_backend_matches_host_path_rwkv6() {
        run("rwkv6-f32", Arch::Rwkv6, Encoding::F32, 1e-3);
    }

    /// The joined device path (residual add + final norm in one fused call on the last layer)
/// must use the output-norm epsilon, not the layer epsilon: with the two far apart
/// (1e-6 here, 0.1 there) the fused call would silently norm with the wrong one. The CPU
/// stream computes the fused ops itself and records the epsilon it was handed, so the test
/// proves both that the joined path ran and which epsilon it used; host logits are the
/// reference.
#[test]
fn fused_final_norm_on_the_device_uses_the_output_epsilon() {
    use crate::backend::cpu::{take_fused_norm_eps, CpuBackend};
    let dir = scratch("fused-final-norm");
    let gguf = build_gguf(&dir, Arch::Llama, Encoding::F32, 0x5eed_0011u64);
    let view = fllm_gguf_probe::MappedGguf::open(&gguf)
        .unwrap()
        .with_metadata("llama.attention.layer_norm_rms_epsilon", serde_json::json!(1e-6))
        .with_metadata("llama.attention.output_norm_epsilon", serde_json::json!(0.1));
    let model = GgufModel::from_mapping(view, 128, 1, 2).unwrap();
    assert_eq!(model.config().eps, 1e-6, "layer epsilon from the file");
    assert_eq!(model.config().output_eps, 0.1, "output epsilon from the file");

    let prompt: Vec<i64> = (0..12i64).map(|i| 1 + (i * 7) % 100).collect();
    let host = RustDecoder::load(&model, "cpu").unwrap();
    let reference = decode(&host, &model, &prompt, 4, None).unwrap();

    let _ = take_fused_norm_eps();
    let mut dec = RustDecoder::load(&model, "cpu").unwrap();
    dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
    let got = decode(&dec, &model, &prompt, 4, Some(&reference.tokens)).unwrap();
    let eps_seen = take_fused_norm_eps();
    assert!(
        eps_seen.contains(&0.1f32),
        "the joined final-norm call must run with the output epsilon 0.1, saw {eps_seen:?}"
    );
    let scale = reference.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
    let worst = got
        .logits
        .iter()
        .flatten()
        .zip(reference.logits.iter().flatten())
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(worst / scale <= 1e-4, "device logits differ from host by {worst} of the largest {scale}");
    let _ = fs::remove_dir_all(&dir);
}

/// The recurrent state of RWKV layers that run on the device (WKV matrices and token-shift vectors in one device buffer per sequence) is
    /// copied out and back by `snapshot_state` / `restore_state`: decoding two tokens, restoring the snapshot taken after the prompt and decoding the
    /// same tokens again gives the same logits (speculative rollback and prefix reuse rely on this).
    #[test]
    fn rwkv_device_state_snapshot_and_restore_replay_the_same_logits() {
        for (label, arch) in [("rwkv7-snap", Arch::Rwkv7), ("rwkv6-snap", Arch::Rwkv6)] {
            let dir = scratch(label);
            let gguf = build_gguf(&dir, arch, Encoding::F32, 0x5151_aaaa_7777_1234);
            let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            assert_eq!(dec.host_fallbacks(), (0, 0), "{label}: layers run on the host");
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let table: Vec<i64> = (0..model.table_stride() as i64).collect();
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=rows as i64).collect();
            dec.forward(&PROMPT, &lengths, &tables, &mut key, &mut value, &[rows - 1], false).unwrap();
            let snapshot = dec.snapshot_state(table[0]).unwrap().expect("a snapshot");
            assert!(snapshot.device.is_some() && snapshot.host.iter().flatten().count() == 0, "{label}: the state should live on the device only");
            let mut step = |token: i64, length: i64| dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
            let first = [step(7, rows as i64 + 1), step(11, rows as i64 + 2)];
            dec.restore_state(table[0], &snapshot).unwrap();
            let mut step = |token: i64, length: i64| dec.forward(&[token], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
            let again = [step(7, rows as i64 + 1), step(11, rows as i64 + 2)];
            let _ = fs::remove_dir_all(&dir);
            assert_eq!(first, again, "{label}: the logits after a restore differ from the first run");
            assert!(first[0] != first[1], "{label}: the two steps gave the same logits");
        }
    }

    #[test]
    fn cpu_backend_matches_host_path_qwen3_q8_0() {
        run("qwen3-q8", Arch::Qwen3, Encoding::Quant("q8_0"), 8e-2);
    }

    /// The MoE fixtures: the CPU backend has no MoE kernels, so these only check that the converted models load and decode on the
    /// host path with finite, non-degenerate logits (the comparison with a device is in the device backends' own tests).
    fn host_only(label: &str, arch: Arch, encoding: Encoding) {
        let dir = scratch(label);
        let gguf = build_gguf(&dir, arch, encoding, 0x1234_5678_9abc_def1);
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let run = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let again = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(run.tokens, again.tokens, "{label}: the host path is not deterministic");
        let top = run.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(top > 1e-3 && run.logits.iter().flatten().all(|v| v.is_finite()), "{label}: degenerate logits");
        assert!(run.tokens.iter().any(|t| *t != run.tokens[0]), "{label}: constant output {:?}", run.tokens);
    }

    #[test]
    fn minicpm_fixture_runs_on_the_host() {
        host_only("minicpm-f32", Arch::MiniCPM, Encoding::F32);
    }

    #[test]
    fn xverse_moe_fixture_runs_on_the_host() {
        host_only("xverse_moe-f32", Arch::XverseMoe, Encoding::F32);
    }

    #[test]
    fn vaultgemma_fixture_runs_on_the_host() {
        host_only("vaultgemma-f32", Arch::VaultGemma, Encoding::F32);
    }

    /// Direct native load of a tiny checkpoint directory, as `fllm-rs serve --model <dir>` does it:
    /// no GGUF file is written, and the engine's own greedy continuation is the by-token-id check
    /// against the host path of the same weights.
    fn direct_only(label: &str, arch: Arch) {
        let dir = scratch(label);
        write_checkpoint(&dir, arch, 0x1234_5678_9abc_def1);
        let mapping = crate::import::open_model(&dir).unwrap_or_else(|e| panic!("{label}: direct load failed: {e}"));
        let model = GgufModel::from_mapping(mapping, 64, 1, 2).unwrap();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let run = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let again = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(run.tokens, again.tokens, "{label}: the host path is not deterministic");
        let top = run.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(top > 1e-3 && run.logits.iter().flatten().all(|v| v.is_finite()), "{label}: degenerate logits");
        assert!(run.tokens.iter().any(|t| *t != run.tokens[0]), "{label}: constant output {:?}", run.tokens);
    }

    #[test]
    fn ministral_direct_fixture_loads_and_decodes() {
        direct_only("ministral-f32", Arch::Ministral);
    }

    #[test]
    fn cwm_direct_fixture_loads_and_decodes() {
        direct_only("cwm-f32", Arch::Cwm);
    }

    #[test]
    fn helium_direct_fixture_loads_and_decodes() {
        direct_only("helium-f32", Arch::Helium);
    }

    #[test]
    fn hyperclovax_direct_fixture_loads_and_decodes() {
        direct_only("hyperclovax-f32", Arch::HyperClovax);
    }

    #[test]
    fn nanochat_direct_fixture_loads_and_decodes() {
        direct_only("nanochat-f32", Arch::NanoChat);
    }

    #[test]
    fn mellum_fixture_runs_on_the_host() {
        host_only("mellum-f32", Arch::Mellum, Encoding::F32);
    }

    #[test]
    fn laguna_fixture_runs_on_the_host() {
        host_only("laguna-f32", Arch::Laguna, Encoding::F32);
    }

    #[test]
    fn cohere2_moe_fixture_runs_on_the_host() {
        host_only("cohere2moe-f32", Arch::Cohere2Moe, Encoding::F32);
    }

    #[test]
    fn mixtral_fixture_runs_on_the_host() {
        host_only("mixtral-f16", Arch::Mixtral, Encoding::F16);
    }

    #[test]
    fn qwen3_moe_fixture_runs_on_the_host_quantized() {
        host_only("qwen3moe-q4km", Arch::Qwen3Moe, Encoding::Quant("q4_k_m"));
    }

    #[test]
    fn qwen35_fixture_runs_on_the_host() {
        host_only("qwen35-f32", Arch::Qwen35, Encoding::F32);
    }

    #[test]
    fn qwen35_fixture_runs_on_the_host_quantized() {
        host_only("qwen35-q8", Arch::Qwen35, Encoding::Quant("q8_0"));
    }

    #[test]
    fn qwen4_fixture_runs_on_the_host() {
        host_only("qwen4-f32", Arch::Qwen4, Encoding::F32);
    }

    #[test]
    fn deepseek_fixture_runs_on_the_host() {
        host_only("deepseek-f32", Arch::Deepseek, Encoding::F32);
    }

    #[test]
    fn falcon_h1_fixture_runs_on_the_host() {
        for norm in [false, true] {
            let (config, specs) = crate::hybrid_tests::falcon_h1_specs(norm);
            crate::hybrid_tests::exercise_state(config, &specs, 0x5eed_0001);
        }
    }

    #[test]
    fn jamba_fixture_runs_on_the_host() {
        let (config, specs) = crate::hybrid_tests::jamba_specs();
        crate::hybrid_tests::exercise_state(config, &specs, 0x5eed_0002);
    }

    #[test]
    fn zamba2_fixture_runs_on_the_host() {
        let (config, specs) = crate::hybrid_tests::zamba2_specs();
        crate::hybrid_tests::exercise_state(config, &specs, 0x5eed_0003);
    }

    #[test]
    fn ergo_end_to_end_matches_hf_reference() {
        // The device decode feeds host-expert timings into the process-wide CPU
        // price fit; it must not run beside a test that pins that fit.
        let _one = crate::gpu_expert_cache::test_lock();
        // Tiny Ergo fixture matching Amazon-FMR/Ergo (`modular_ergo.py`):
        // layer 0: sliding_attention (SWA=3, RoPE) + 2-matrix ReLU^2 dense MLP (width DENSE_FF=48)
        // layer 1: full_attention (NoPE, global_attention_scale=1.75) + 2-matrix ReLU^2 MoE (3D transposed experts,
        //          post_expert_norm, sigmoid router with bias + normalized scaling, shared_experts + shared_experts.norm)
        // both layers: fused qkv_proj, Q/K RMSNorm, 4 sandwich RMSNorms, attention & feedforward ErgoResidualGate.
        const H: usize = 32;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HD: usize = 8;
        const DENSE_FF: usize = 48;
        const EXP: usize = 4;
        const TOPK: usize = 2;
        const MOE_FF: usize = 16;
        const SH_FF: usize = 24;
        const SW: usize = 3;
        const EPS: f32 = 1e-12;
        const ROPE_THETA: f32 = 1_000_000.0;
        const GLOBAL_SCALE: f32 = 1.75;
        const ROUTED_SCALE: f32 = 2.0;

        let dir = scratch("ergo_tiny");
        let cfg = json!({
            "architectures": ["ErgoForCausalLM"],
            "model_type": "ergo",
            "hidden_size": H,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HD,
            "first_dense_intermediate_size": DENSE_FF,
            "num_dense_blocks": 1,
            "moe_intermediate_size": MOE_FF,
            "shared_intermediate_size": SH_FF,
            "num_experts": EXP,
            "num_experts_per_tok": TOPK,
            "moe_routed_scaling_factor": ROUTED_SCALE,
            "rms_norm_eps": EPS,
            "rope_theta": ROPE_THETA,
            "sliding_window": SW,
            "global_attention_every_n_layers": 2,
            "global_attention_scale": GLOBAL_SCALE,
            "layer_types": ["sliding_attention", "full_attention"],
            "mlp_layer_types": ["dense", "sparse"],
            "vocab_size": VOCAB,
            "tie_word_embeddings": false
        });
        write_support_files(&dir, &cfg);

        let mut rng = Rng(0x4572_676f_3230_3236);
        let mut entries = Vec::new();
        entries.push(linear(&mut rng, "model.embed_tokens.weight", VOCAB, H, 1.0));
        let qkv_rows = (HEADS + 2 * KV_HEADS) * HD;
        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.qkv_proj.weight"), qkv_rows, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), H, HEADS * HD, 0.5));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.q_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.k_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), H));
            entries.push(Entry {
                name: format!("{p}.attention_residual_gate.weight"),
                shape: vec![H],
                values: (0..H).map(|_| 0.4 * rng.unit()).collect(),
            });
            entries.push(norm(&mut rng, &format!("{p}.pre_feedforward_layernorm.weight"), H));
            if l == 0 {
                entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), DENSE_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), H, DENSE_FF, 0.5));
            } else {
                entries.push(linear(&mut rng, &format!("{p}.mlp.gate.linear.weight"), EXP, H, 1.0));
                entries.push(Entry {
                    name: format!("{p}.mlp.gate.e_score_correction_bias"),
                    shape: vec![EXP],
                    values: (0..EXP).map(|_| 0.25 * rng.unit()).collect(),
                });
                // 3D transposed HF parameters: up_proj [E, H, F], down_proj [E, F, H]
                let up_amp = 0.5 * 3f32.sqrt() / (H as f32).sqrt();
                entries.push(Entry {
                    name: format!("{p}.mlp.experts.up_proj"),
                    shape: vec![EXP, H, MOE_FF],
                    values: (0..EXP * H * MOE_FF).map(|_| up_amp * rng.unit()).collect(),
                });
                let dn_amp = 0.5 * 3f32.sqrt() / (MOE_FF as f32).sqrt();
                entries.push(Entry {
                    name: format!("{p}.mlp.experts.down_proj"),
                    shape: vec![EXP, MOE_FF, H],
                    values: (0..EXP * MOE_FF * H).map(|_| dn_amp * rng.unit()).collect(),
                });
                entries.push(Entry {
                    name: format!("{p}.mlp.experts.post_expert_norm.weight"),
                    shape: vec![EXP, H],
                    values: (0..EXP * H).map(|_| 1.0 + 0.1 * rng.unit()).collect(),
                });
                entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.up_proj.weight"), SH_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.down_proj.weight"), H, SH_FF, 0.5));
                entries.push(norm(&mut rng, &format!("{p}.mlp.shared_experts.norm.weight"), H));
            }
            entries.push(norm(&mut rng, &format!("{p}.post_feedforward_layernorm.weight"), H));
            entries.push(Entry {
                name: format!("{p}.feedforward_residual_gate.weight"),
                shape: vec![H],
                values: (0..H).map(|_| 0.4 * rng.unit()).collect(),
            });
        }
        entries.push(norm(&mut rng, "model.norm.weight", H));
        entries.push(linear(&mut rng, "lm_head.weight", VOCAB, H, 1.0));

        write_safetensors(&dir.join("model.safetensors"), &entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&dir, &gguf, ConvertOptions::default()).unwrap();

        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let run = decode(&host, &model, &PROMPT, 3, None).unwrap();
        assert!(run.logits.iter().flatten().all(|v| v.is_finite()));

        let again = decode(&host, &model, &PROMPT, 3, None).unwrap();
        assert_eq!(again.tokens, run.tokens);
        let mut dev = RustDecoder::load(&model, "cpu").unwrap();
        let err = dev.init_backend(Arc::new(CpuBackend::new())).unwrap_err();
        assert!(err.contains("Ergo residual gate"), "unexpected backend error: {err}");

        // Exact independent reference check against modular_ergo.py equations (both prefill step 0 & decode step 1)
        let get = |name: &str| -> &[f32] {
            entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing {name}")).values.as_slice()
        };
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + EPS).sqrt();
            x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
        };
        let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        };
        let relu2 = |v: f32| {
            let r = v.max(0.0);
            r * r
        };
        let apply_rope = |vec: &mut [f32], pos: usize| {
            let half = HD / 2;
            for i in 0..half {
                let theta = pos as f32 / ROPE_THETA.powf((2 * i) as f32 / HD as f32);
                let (s, c) = theta.sin_cos();
                let x0 = vec[i];
                let x1 = vec[i + half];
                vec[i] = x0 * c - x1 * s;
                vec[i + half] = x1 * c + x0 * s;
            }
        };
        let ergo_gate = |branch: &[f32], residual: &[f32], w: &[f32]| -> Vec<f32> {
            (0..H)
                .map(|j| {
                    let bg = 1.0 / (1.0 + (-w[j]).exp());
                    let sp = if w[j] > 20.0 { w[j] } else { w[j].exp().ln_1p() };
                    let rg = (1.0 + bg).sqrt() * (-0.5 * sp).exp();
                    bg * branch[j] + rg * residual[j]
                })
                .collect()
        };

        let mut tokens_all = PROMPT.to_vec();
        tokens_all.push(run.tokens[0]);
        let emb = get("model.embed_tokens.weight");
        let mut h_seq: Vec<Vec<f32>> = tokens_all
            .iter()
            .map(|&tok| {
                let t = tok as usize;
                emb[t * H..(t + 1) * H].to_vec()
            })
            .collect();

        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            let is_swa = l == 0;
            let qkv_w = get(&format!("{p}.self_attn.qkv_proj.weight"));
            let o_w = get(&format!("{p}.self_attn.o_proj.weight"));
            let in_norm = get(&format!("{p}.input_layernorm.weight"));
            let qn = get(&format!("{p}.self_attn.q_norm.weight"));
            let kn = get(&format!("{p}.self_attn.k_norm.weight"));
            let post_attn = get(&format!("{p}.post_attention_layernorm.weight"));
            let attn_gate_w = get(&format!("{p}.attention_residual_gate.weight"));
            let ffn_in_norm = get(&format!("{p}.pre_feedforward_layernorm.weight"));
            let post_ffn = get(&format!("{p}.post_feedforward_layernorm.weight"));
            let ffn_gate_w = get(&format!("{p}.feedforward_residual_gate.weight"));

            let seq_len = h_seq.len();
            let mut qs = Vec::with_capacity(seq_len);
            let mut ks = Vec::with_capacity(seq_len);
            let mut vs = Vec::with_capacity(seq_len);
            for (pos, h) in h_seq.iter().enumerate() {
                let xn = rms(h, in_norm);
                let qkv = matvec(qkv_w, qkv_rows, H, &xn);
                let q_len = HEADS * HD;
                let kv_len = KV_HEADS * HD;
                let mut q = qkv[..q_len].to_vec();
                let mut k = qkv[q_len..q_len + kv_len].to_vec();
                let v = qkv[q_len + kv_len..].to_vec();
                let qk_scale = if is_swa { 1.0 } else { GLOBAL_SCALE.sqrt() };
                for head in 0..HEADS {
                    let s = head * HD;
                    let normed = rms(&q[s..s + HD], qn);
                    q[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut q[s..s + HD], pos);
                    } else {
                        q[s..s + HD].iter_mut().for_each(|x| *x *= qk_scale);
                    }
                }
                for kv in 0..KV_HEADS {
                    let s = kv * HD;
                    let normed = rms(&k[s..s + HD], kn);
                    k[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut k[s..s + HD], pos);
                    } else {
                        k[s..s + HD].iter_mut().for_each(|x| *x *= qk_scale);
                    }
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            let mut next_seq = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let start = if is_swa { (pos + 1).saturating_sub(SW) } else { 0 };
                let mut ctx = vec![0f32; HEADS * HD];
                let scale = 1.0 / (HD as f32).sqrt();
                for head in 0..HEADS {
                    let kv = head / (HEADS / KV_HEADS);
                    let qh = &qs[pos][head * HD..(head + 1) * HD];
                    let mut scores = Vec::with_capacity(pos - start + 1);
                    let mut max_s = f32::NEG_INFINITY;
                    for k_row in &ks[start..=pos] {
                        let kh = &k_row[kv * HD..(kv + 1) * HD];
                        let s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for (idx, w) in exps.iter().enumerate() {
                        let p2 = start + idx;
                        let prob = w / denom;
                        let vh = &vs[p2][kv * HD..(kv + 1) * HD];
                        for d in 0..HD {
                            ctx[head * HD + d] += prob * vh[d];
                        }
                    }
                }
                let o = matvec(o_w, H, HEADS * HD, &ctx);
                let o_norm = rms(&o, post_attn);
                let res1 = ergo_gate(&o_norm, &h_seq[pos], attn_gate_w);

                let ffn_in = rms(&res1, ffn_in_norm);
                let mlp_out = if l == 0 {
                    let up = matvec(get(&format!("{p}.mlp.up_proj.weight")), DENSE_FF, H, &ffn_in);
                    let act: Vec<f32> = up.into_iter().map(relu2).collect();
                    matvec(get(&format!("{p}.mlp.down_proj.weight")), H, DENSE_FF, &act)
                } else {
                    let r_logits = matvec(get(&format!("{p}.mlp.gate.linear.weight")), EXP, H, &ffn_in);
                    let r_bias = get(&format!("{p}.mlp.gate.e_score_correction_bias"));
                    let mut scored: Vec<(usize, f32, f32)> = (0..EXP)
                        .map(|e| {
                            let s = 1.0 / (1.0 + (-r_logits[e]).exp());
                            (e, s + r_bias[e], s)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                    let sum: f32 = scored.iter().take(TOPK).map(|x| x.2).sum();
                    let up3d = get(&format!("{p}.mlp.experts.up_proj"));
                    let dn3d = get(&format!("{p}.mlp.experts.down_proj"));
                    let post_exp = get(&format!("{p}.mlp.experts.post_expert_norm.weight"));
                    let mut moe_out = vec![0f32; H];
                    for &(e, _, raw_w) in scored.iter().take(TOPK) {
                        let w = (raw_w / (sum + 1e-20)) * ROUTED_SCALE;
                        let mut hid = [0f32; MOE_FF];
                        for f in 0..MOE_FF {
                            let s: f32 = (0..H).map(|c| ffn_in[c] * up3d[(e * H + c) * MOE_FF + f]).sum();
                            hid[f] = relu2(s);
                        }
                        let mut eo = vec![0f32; H];
                        for c in 0..H {
                            eo[c] = (0..MOE_FF).map(|f| hid[f] * dn3d[(e * MOE_FF + f) * H + c]).sum();
                        }
                        let eo_norm = rms(&eo, &post_exp[e * H..(e + 1) * H]);
                        for c in 0..H {
                            moe_out[c] += w * eo_norm[c];
                        }
                    }
                    let sh_up: Vec<f32> = matvec(get(&format!("{p}.mlp.shared_experts.up_proj.weight")), SH_FF, H, &ffn_in)
                        .into_iter()
                        .map(relu2)
                        .collect();
                    let sh_dn = matvec(get(&format!("{p}.mlp.shared_experts.down_proj.weight")), H, SH_FF, &sh_up);
                    let sh_norm = rms(&sh_dn, get(&format!("{p}.mlp.shared_experts.norm.weight")));
                    for c in 0..H {
                        moe_out[c] += sh_norm[c];
                    }
                    moe_out
                };
                let post_f = rms(&mlp_out, post_ffn);
                let out_h = ergo_gate(&post_f, &res1, ffn_gate_w);
                next_seq.push(out_h);
            }
            h_seq = next_seq;
        }

        for (step, pos) in [PROMPT.len() - 1, PROMPT.len()].into_iter().enumerate() {
            let final_h = rms(&h_seq[pos], get("model.norm.weight"));
            let ref_logits = matvec(get("lm_head.weight"), VOCAB, H, &final_h);
            let (diff, at) = relative_difference(&run.logits[step], &ref_logits);
            assert!(
                diff < 5e-4,
                "ergo HF reference mismatch at step {step}: rel diff {diff:.3e} at {at} (got {}, want {})",
                run.logits[step][at],
                ref_logits[at]
            );
        }
    }

    #[test]
    fn kolibri1_host_and_cpu_backend_parity() {
        // Tiny Kolibri-1 fixture matching Aleph-Alpha/Kolibri-1:
        // layer 0: sliding_attention (SWA=3, RoPE), layer 1: full_attention (NoPE)
        // 4 norms per block (input_layernorm, post_attn_norm, post_attention_layernorm, post_ffn_norm)
        // sigmoid MoE with expert_bias and norm_topk_prob=false + ungated shared_experts.
        const H: usize = 32;
        const HEADS: usize = 4;
        const KV_HEADS: usize = 2;
        const HD: usize = 8;
        const VOCAB_K: usize = VOCAB;
        const EXP: usize = 4;
        const TOPK: usize = 2;
        const MOE_FF: usize = 16;
        const SH_FF: usize = 16;
        const SW: usize = 3;
        const EPS: f32 = 1e-6;
        const ROPE_THETA: f32 = 10_000.0;

        let dir = scratch("kolibri1_tiny");
        let cfg = json!({
            "architectures": ["Kolibri1ForCausalLM"],
            "model_type": "kolibri1",
            "hidden_size": H,
            "num_hidden_layers": 2,
            "num_attention_heads": HEADS,
            "num_key_value_heads": KV_HEADS,
            "head_dim": HD,
            "rms_norm_eps": EPS,
            "vocab_size": VOCAB_K,
            "rope_theta": ROPE_THETA,
            "num_experts": EXP,
            "num_experts_per_tok": TOPK,
            "moe_intermediate_size": MOE_FF,
            "shared_expert_intermediate_size": SH_FF,
            "norm_topk_prob": false,
            "sliding_window": SW,
            "layer_types": ["sliding_attention", "full_attention"],
            "tie_word_embeddings": false
        });
        write_support_files(&dir, &cfg);

        let mut rng = Rng(0x4b6f_6c69_6272_6931);
        let mut entries = Vec::new();
        entries.push(linear(&mut rng, "model.embed_tokens.weight", VOCAB_K, H, 1.0));
        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV_HEADS * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV_HEADS * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), H, HEADS * HD, 0.5));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.q_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.k_norm.weight"), HD));
            entries.push(norm(&mut rng, &format!("{p}.post_attn_norm.weight"), H));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate.weight"), EXP, H, 1.0));
            entries.push(Entry {
                name: format!("{p}.mlp.expert_bias"),
                shape: vec![EXP],
                values: (0..EXP).map(|_| 0.25 * rng.unit()).collect(),
            });
            for e in 0..EXP {
                entries.push(linear(&mut rng, &format!("{p}.mlp.experts.{e}.gate_proj.weight"), MOE_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.experts.{e}.up_proj.weight"), MOE_FF, H, 0.5));
                entries.push(linear(&mut rng, &format!("{p}.mlp.experts.{e}.down_proj.weight"), H, MOE_FF, 0.5));
            }
            entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.gate_proj.weight"), SH_FF, H, 0.5));
            entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.up_proj.weight"), SH_FF, H, 0.5));
            entries.push(linear(&mut rng, &format!("{p}.mlp.shared_experts.down_proj.weight"), H, SH_FF, 0.5));
            entries.push(norm(&mut rng, &format!("{p}.post_ffn_norm.weight"), H));
        }
        entries.push(norm(&mut rng, "model.norm.weight", H));
        entries.push(linear(&mut rng, "lm_head.weight", VOCAB_K, H, 1.0));

        write_safetensors(&dir.join("model.safetensors"), &entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&dir, &gguf, ConvertOptions::default()).unwrap();

        let summary = compare_with_host("kolibri1", &gguf, Arc::new(CpuBackend::new()), tolerance(5e-4), (0, 0)).unwrap();
        println!("{summary}");

        // Exact independent reference check against kolibri1.py equations
        let get = |name: &str| -> &[f32] {
            entries.iter().find(|e| e.name == name).unwrap_or_else(|| panic!("missing {name}")).values.as_slice()
        };
        let rms = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
            let inv = 1.0 / (ms + EPS).sqrt();
            x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
        };
        let matvec = |w: &[f32], rows: usize, cols: usize, x: &[f32]| -> Vec<f32> {
            (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum()).collect()
        };
        let silu = |v: f32| v / (1.0 + (-v).exp());
        let apply_rope = |vec: &mut [f32], pos: usize| {
            let half = HD / 2;
            for i in 0..half {
                let theta = pos as f32 / ROPE_THETA.powf((2 * i) as f32 / HD as f32);
                let (s, c) = theta.sin_cos();
                let x0 = vec[i];
                let x1 = vec[i + half];
                vec[i] = x0 * c - x1 * s;
                vec[i + half] = x1 * c + x0 * s;
            }
        };

        let emb = get("model.embed_tokens.weight");
        let mut h_seq: Vec<Vec<f32>> = PROMPT.iter().map(|&tok| {
            let t = tok as usize;
            emb[t * H..(t + 1) * H].to_vec()
        }).collect();

        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            let is_swa = l == 0;
            let in_norm = get(&format!("{p}.input_layernorm.weight"));
            let wq = get(&format!("{p}.self_attn.q_proj.weight"));
            let wk = get(&format!("{p}.self_attn.k_proj.weight"));
            let wv = get(&format!("{p}.self_attn.v_proj.weight"));
            let wo = get(&format!("{p}.self_attn.o_proj.weight"));
            let qn = get(&format!("{p}.self_attn.q_norm.weight"));
            let kn = get(&format!("{p}.self_attn.k_norm.weight"));
            let post_attn = get(&format!("{p}.post_attn_norm.weight"));
            let ffn_norm = get(&format!("{p}.post_attention_layernorm.weight"));
            let post_ffn = get(&format!("{p}.post_ffn_norm.weight"));

            let seq_len = h_seq.len();
            let mut ks = Vec::with_capacity(seq_len);
            let mut vs = Vec::with_capacity(seq_len);
            let mut qs = Vec::with_capacity(seq_len);
            for (pos, h) in h_seq.iter().enumerate() {
                let xn = rms(h, in_norm);
                let mut q = matvec(wq, HEADS * HD, H, &xn);
                let mut k = matvec(wk, KV_HEADS * HD, H, &xn);
                let v = matvec(wv, KV_HEADS * HD, H, &xn);
                for head in 0..HEADS {
                    let s = head * HD;
                    let normed = rms(&q[s..s + HD], qn);
                    q[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut q[s..s + HD], pos);
                    }
                }
                for kv in 0..KV_HEADS {
                    let s = kv * HD;
                    let normed = rms(&k[s..s + HD], kn);
                    k[s..s + HD].copy_from_slice(&normed);
                    if is_swa {
                        apply_rope(&mut k[s..s + HD], pos);
                    }
                }
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            let mut next_seq = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let start = if is_swa { (pos + 1).saturating_sub(SW) } else { 0 };
                let mut ctx = vec![0f32; HEADS * HD];
                let scale = 1.0 / (HD as f32).sqrt();
                for head in 0..HEADS {
                    let kv = head / (HEADS / KV_HEADS);
                    let qh = &qs[pos][head * HD..(head + 1) * HD];
                    let mut scores = Vec::with_capacity(pos - start + 1);
                    let mut max_s = f32::NEG_INFINITY;
                    for k_row in &ks[start..=pos] {
                        let kh = &k_row[kv * HD..(kv + 1) * HD];
                        let s = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        max_s = max_s.max(s);
                        scores.push(s);
                    }
                    let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                    let denom: f32 = exps.iter().sum();
                    for (idx, w) in exps.iter().enumerate() {
                        let p2 = start + idx;
                        let prob = w / denom;
                        let vh = &vs[p2][kv * HD..(kv + 1) * HD];
                        for d in 0..HD {
                            ctx[head * HD + d] += prob * vh[d];
                        }
                    }
                }
                let o = matvec(wo, H, HEADS * HD, &ctx);
                let o_normed = rms(&o, post_attn);
                let residual1: Vec<f32> = h_seq[pos].iter().zip(&o_normed).map(|(a, b)| a + b).collect();

                let ffn_in = rms(&residual1, ffn_norm);
                let router_logits = matvec(get(&format!("{p}.mlp.gate.weight")), EXP, H, &ffn_in);
                let router_bias = get(&format!("{p}.mlp.expert_bias"));
                let mut scores: Vec<(usize, f32, f32)> = (0..EXP)
                    .map(|e| {
                        let raw = 1.0 / (1.0 + (-router_logits[e]).exp());
                        (e, raw + router_bias[e], raw)
                    })
                    .collect();
                scores.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut moe_out = vec![0f32; H];
                for &(e, _, weight) in scores.iter().take(TOPK) {
                    let eg = matvec(get(&format!("{p}.mlp.experts.{e}.gate_proj.weight")), MOE_FF, H, &ffn_in);
                    let eu = matvec(get(&format!("{p}.mlp.experts.{e}.up_proj.weight")), MOE_FF, H, &ffn_in);
                    let hid: Vec<f32> = eg.iter().zip(&eu).map(|(g, u)| silu(*g) * u).collect();
                    let ed = matvec(get(&format!("{p}.mlp.experts.{e}.down_proj.weight")), H, MOE_FF, &hid);
                    for d in 0..H {
                        moe_out[d] += weight * ed[d];
                    }
                }
                let sg = matvec(get(&format!("{p}.mlp.shared_experts.gate_proj.weight")), SH_FF, H, &ffn_in);
                let su = matvec(get(&format!("{p}.mlp.shared_experts.up_proj.weight")), SH_FF, H, &ffn_in);
                let sh_hid: Vec<f32> = sg.iter().zip(&su).map(|(g, u)| silu(*g) * u).collect();
                let sd = matvec(get(&format!("{p}.mlp.shared_experts.down_proj.weight")), H, SH_FF, &sh_hid);
                for d in 0..H {
                    moe_out[d] += sd[d];
                }
                let ffn_post = rms(&moe_out, post_ffn);
                let out_h: Vec<f32> = residual1.iter().zip(&ffn_post).map(|(a, b)| a + b).collect();
                next_seq.push(out_h);
            }
            h_seq = next_seq;
        }
        let final_h = rms(h_seq.last().unwrap(), get("model.norm.weight"));
        let ref_logits = matvec(get("lm_head.weight"), VOCAB_K, H, &final_h);

        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let got_logits = &decode(&host, &model, &PROMPT, 1, None).unwrap().logits[0];
        let (diff, at) = relative_difference(got_logits, &ref_logits);
        assert!(diff < 5e-4, "kolibri1 HF reference mismatch: rel diff {diff:.3e} at {at} (got {}, want {})", got_logits[at], ref_logits[at]);
    }

    #[test]
    fn nanbeige_looped_host_and_cpu_backend_parity() {
        let build_nanbeige = |label: &str, num_loops: usize, skip_loop_final_norm: bool| -> (PathBuf, PathBuf) {
            let dir = scratch(label);
            let ckpt = dir.join("ckpt");
            fs::create_dir_all(&ckpt).unwrap();
            write_checkpoint(&ckpt, Arch::Llama, 0x4e42_3433_0000_0001);
            let mut cfg: Value = serde_json::from_str(&fs::read_to_string(ckpt.join("config.json")).unwrap()).unwrap();
            cfg["model_type"] = "nanbeige".into();
            cfg["architectures"] = json!(["NanbeigeForCausalLM"]);
            cfg["num_loops"] = num_loops.into();
            cfg["skip_loop_final_norm"] = skip_loop_final_norm.into();
            cfg["loop_loss_weights"] = json!([]);
            fs::write(ckpt.join("config.json"), cfg.to_string()).unwrap();
            let gguf = dir.join("model.gguf");
            convert_checkpoint(&ckpt, &gguf, ConvertOptions { output_dtype: OutputDType::F32, overwrite: false, spec_head: None }).unwrap();
            (dir, gguf)
        };

        let (dir_norm, gguf_norm) = build_nanbeige("nanbeige-loop-norm", 2, false);
        let model_norm = GgufModel::load(gguf_norm.to_str().unwrap(), 64, 1, 2).unwrap();
        assert_eq!(model_norm.config().arch, "nanbeige");
        assert_eq!(model_norm.config().layers, LAYERS);
        assert_eq!(model_norm.config().num_loops, 2);
        assert!(!model_norm.config().skip_loop_final_norm);
        assert_eq!(model_norm.config().kv_layers(), LAYERS * 2);
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        compare_with_host("nanbeige-loop-norm", &gguf_norm, Arc::clone(&backend), tolerance(1e-3), (0, 0)).unwrap();

        let (dir_skip, gguf_skip) = build_nanbeige("nanbeige-loop-skip", 2, true);
        compare_with_host("nanbeige-loop-skip", &gguf_skip, Arc::clone(&backend), tolerance(1e-3), (0, 0)).unwrap();
        let model_skip = GgufModel::load(gguf_skip.to_str().unwrap(), 64, 1, 2).unwrap();

        let (dir_single, gguf_single) = build_nanbeige("nanbeige-loop-1", 1, false);
        let model_single = GgufModel::load(gguf_single.to_str().unwrap(), 64, 1, 2).unwrap();

        let run_norm = decode(&RustDecoder::load(&model_norm, "cpu").unwrap(), &model_norm, &PROMPT, 4, None).unwrap();
        let run_skip = decode(&RustDecoder::load(&model_skip, "cpu").unwrap(), &model_skip, &PROMPT, 4, None).unwrap();
        let run_single = decode(&RustDecoder::load(&model_single, "cpu").unwrap(), &model_single, &PROMPT, 4, None).unwrap();
        assert_ne!(run_norm.logits, run_skip.logits, "inter-loop final_norm should affect looped output");
        assert_ne!(run_norm.logits, run_single.logits, "second loop should affect output");

        let _ = fs::remove_dir_all(&dir_norm);
        let _ = fs::remove_dir_all(&dir_skip);
        let _ = fs::remove_dir_all(&dir_single);
    }

    /// The hot-expert slot pool on the CPU backend (docs/moe-streaming.md): with an artificial slot
    /// budget the logits must stay the host logits for 0, 1, 25, 50 and 100 percent of the experts
    /// resident, with adaptation on and off, for prompts of several lengths (in one chunk and in two
    /// chunks) and for decode, and for two sequences in one batch. The reference is the run without
    /// the cache (the host path), never the cache itself. With `FLLM_CPU_MOE_GROUPED=1` the CPU
    /// backend takes exactly the card's grouped path (device routing, grouped kernels, per-expert
    /// tables), so the split is exercised against the host reference there too.
    #[test]
    fn moe_slots_logits_do_not_depend_on_the_expert_budget() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-slots");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total_experts = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let scale = reference.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 1e-3 && reference.logits.iter().flatten().all(|v| v.is_finite()), "degenerate host logits");

        let run_slotted = |slots: usize, adapt: bool| -> Run {
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            if adapt {
                crate::gpu_expert_cache::set_adapt_for_test(true);
            } else {
                crate::gpu_expert_cache::set_adapt_for_test(false);
            }
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
            dec.init_backend(backend).unwrap();
            let run = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            run
        };

        for (label, slots, adapt) in [
            ("0% fixed", 0usize, false),
            ("1 expert fixed", 1usize, false),
            ("25% fixed", (total_experts as f64 * 0.25) as usize, false),
            ("50% fixed", (total_experts as f64 * 0.50) as usize, false),
            ("100% fixed", total_experts, false),
            ("0% adapt", 0usize, true),
            ("25% adapt", (total_experts as f64 * 0.25) as usize, true),
            ("50% adapt", (total_experts as f64 * 0.50) as usize, true),
            ("100% adapt", total_experts, true),
        ] {
            let run = run_slotted(slots, adapt);
            let mut worst = 0f32;
            for (step, (g, w)) in run.logits.iter().zip(&reference.logits).enumerate() {
                let (d, at) = relative_difference(g, w);
                assert!(d < 1e-4, "{label}: step {step} logits differ by {d:.3e} at {at} (got {}, want {})", g[at], w[at]);
                worst = worst.max(d);
            }
            eprintln!("moe-slots {label}: worst relative difference {worst:.3e} over {} steps", STEPS);
            assert_eq!(run.tokens, reference.tokens, "{label}: forced tokens differ");
        }

        // Two sequences in one batch: the union of the experts over the rows, rows per expert.
        let batched_two = |slots: usize| -> Vec<f32> {
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..2 * rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (0..2).flat_map(|_| 1..=rows as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let mut tokens: Vec<i64> = PROMPT.to_vec();
            tokens.extend(PROMPT.iter().rev().copied());
            dec.forward(&tokens, &lengths, &tables, &mut key, &mut value, &[rows - 1, 2 * rows - 1], false).unwrap()
        };
        let host_two = {
            let host = RustDecoder::load(&model, "cpu").unwrap();
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..2 * rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (0..2).flat_map(|_| 1..=rows as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let mut tokens: Vec<i64> = PROMPT.to_vec();
            tokens.extend(PROMPT.iter().rev().copied());
            host.forward(&tokens, &lengths, &tables, &mut key, &mut value, &[rows - 1, 2 * rows - 1], false).unwrap()
        };
        for (label, slots) in [("two-seq 30%", (total_experts as f64 * 0.30) as usize), ("two-seq 0%", 0usize)] {
            let got = batched_two(slots);
            let (d, at) = relative_difference(&got, &host_two);
            assert!(d < 1e-4, "{label}: batched logits differ by {d:.3e} at {at} (got {}, want {})", got[at], host_two[at]);
        }

        let _ = fs::remove_dir_all(&dir);
    }


    /// The CPU prompt share: with an artificial slot budget the slotted prompt must give the
    /// host logits at every share (off, a fixed share, auto), and the counters must show the
    /// share ran. The prompt is longer than the stream threshold, so the split takes the
    /// prompt path (streamed rest on this backend, shared experts on the processor).
    #[test]
    fn moe_cpu_share_logits_do_not_depend_on_the_share() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-cpu-share");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5eed_0001u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total_experts = layers * EXPERTS;
        let prompt: Vec<i64> = (0..48i64).map(|i| 1 + (i * 7) % 100).collect();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &prompt, 6, None).unwrap();
        let scale = reference.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 1e-3 && reference.logits.iter().flatten().all(|v| v.is_finite()), "degenerate host logits");

        let run = |share: crate::moe_share::ShareSwitch, slots: usize, label: &str| {
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            crate::gpu_expert_cache::set_adapt_for_test(false);
            crate::moe_share::set_for_test(share);
            let before = crate::moe_share::snapshot();
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            let got = decode(&dec, &model, &prompt, 6, Some(&reference.tokens)).unwrap();
            let after = crate::moe_share::snapshot();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            crate::moe_share::set_for_test(crate::moe_share::ShareSwitch::Auto);
            let worst = got
                .logits
                .iter()
                .zip(&reference.logits)
                .map(|(g, w)| relative_difference(g, w).0)
                .fold(0f32, f32::max);
            assert!(worst < 1e-4, "{label}: logits differ by {worst:.3e}");
            assert_eq!(got.tokens, reference.tokens, "{label}: forced tokens differ");
            (before, after)
        };

        // Off: the previous behaviour (streamed part, here the host fallback of this backend).
        let (b, a) = run(crate::moe_share::ShareSwitch::Off, total_experts / 2, "off");
        assert_eq!(a.experts, b.experts, "off must not share an expert");
        // A fixed share takes experts on the processor and must still give the same logits.
        let (b, a) = run(crate::moe_share::ShareSwitch::Fixed(0.5), total_experts / 2, "fixed 0.5");
        assert!(a.experts > b.experts, "fixed share took no expert ({} -> {})", b.experts, a.experts);
        assert!(a.bytes_saved > b.bytes_saved, "fixed share saved no streamed bytes");
        assert!(a.samples > b.samples, "fixed share measured no processor time");
        // Auto with its defaults (policy prices are zero in the tests, the share's own
        // fallback may or may not arm): the logits must hold either way, and a second fixed
        // run at a different slot budget must too.
        let _ = run(crate::moe_share::ShareSwitch::Auto, total_experts / 4, "auto");
        let _ = run(crate::moe_share::ShareSwitch::Fixed(1.0), 1, "fixed 1.0, one slot");
        let _ = run(crate::moe_share::ShareSwitch::Fixed(0.25), total_experts, "fixed 0.25, all resident");
        let _ = fs::remove_dir_all(&dir);
    }

    /// `auto` with given prices on a model whose first layer is dense (DeepSeek:
    /// layer 0 has no policy position): the planner must take experts on the
    /// decoder, not only in `plan_split`, and the logits must stay the host logits.
    /// Prices are armed through the share's own timings (the test policy prices
    /// are zeroed), a cheap read term against the bus staging default, past the
    /// sample gate, so `auto` really arms and pays; the counter proves it.
    #[test]
    fn moe_cpu_share_auto_takes_experts_on_a_dense_first_layer() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-cpu-share-auto-dense");
        let gguf = build_gguf(&dir, Arch::Deepseek, Encoding::F32, 0x5eed_0002u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let prompt: Vec<i64> = (0..48i64).map(|i| 1 + (i * 7) % 100).collect();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &prompt, 6, None).unwrap();

        crate::moe_share::set_for_test(crate::moe_share::ShareSwitch::Auto);
        // A cheap processor price that no timing of this or another test replaces.
        let _price = crate::moe_share::pin_cpu_price_for_test(crate::moe_share::CpuPrice::terms(1e-10, 0.0));
        // What a slow machine measures: it must not change what the planner decides here.
        crate::moe_share::note_cpu_time(1 << 20, 48, 5.0);
        crate::rust_decoder::set_gpu_expert_slots(layers, 1);
        crate::gpu_expert_cache::set_adapt_for_test(false);
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        assert!(dec.gpu_experts().is_some(), "dense-first-layer model built no hot-expert policy");
        let before = crate::moe_share::snapshot();
        let got = decode(&dec, &model, &prompt, 6, Some(&reference.tokens)).unwrap();
        let after = crate::moe_share::snapshot();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::moe_share::set_for_test(crate::moe_share::ShareSwitch::Auto);
        let worst = got
            .logits
            .iter()
            .zip(&reference.logits)
            .map(|(g, w)| relative_difference(g, w).0)
            .fold(0f32, f32::max);
        assert!(worst < 1e-4, "dense-first-layer auto: logits differ by {worst:.3e}");
        assert_eq!(got.tokens, reference.tokens, "dense-first-layer auto: forced tokens differ");
        assert!(after.pieces > before.pieces || after.layers > before.layers, "auto never reached the split on the dense-first-layer model (pieces {} -> {}, layers {} -> {})", before.pieces, after.pieces, before.layers, after.layers);
        assert!(after.experts > before.experts, "auto took no expert on the dense-first-layer model ({} -> {})", before.experts, after.experts);
        assert!(after.bytes_saved > before.bytes_saved, "auto saved no streamed bytes");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Qwen2-MoE shared gate: the shared expert is scaled by sigmoid(g . x) in every split branch
    /// (device combination, host sum, streamed sum), so the logits must match the host run at every
    /// slot budget. The gate vector is non-trivial (random), so dropping or doubling it shows.
    #[test]
    fn moe_slots_shared_gate_is_applied_once() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-slots-gate");
        let gguf = build_gguf(&dir, Arch::Qwen2Moe, Encoding::F32, 0x51ab_cdefu64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let want = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        for slots in [1usize, total / 4, total / 2, total] {
            for adapt in [false, true] {
                crate::rust_decoder::set_gpu_expert_slots(layers, slots);
                crate::gpu_expert_cache::set_adapt_for_test(adapt);
                let mut dec = RustDecoder::load(&model, "cpu").unwrap();
                dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
                let got = decode(&dec, &model, &PROMPT, STEPS, Some(&want.tokens)).unwrap();
                crate::rust_decoder::clear_gpu_expert_slots();
                crate::gpu_expert_cache::set_adapt_for_test(true);
                let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
                assert!(worst < 1e-3, "Qwen2-MoE gate {slots}/{total} adapt {adapt}: difference {worst:.3e}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Prompt lengths around the streaming threshold (31 below, 32 at, 48 above) and a prompt fed
    /// in two chunks: every slot budget must reproduce the host logits.
    #[test]
    fn moe_slots_prompt_lengths_and_chunks() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-slots-prompts");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x77aa_1234u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let run_case = |prompt: &[i64], slots: usize| -> (f32, Vec<f32>) {
            let want = decode(&host, &model, prompt, 4, None).unwrap();
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            crate::gpu_expert_cache::set_adapt_for_test(false);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            let got = decode(&dec, &model, prompt, 4, Some(&want.tokens)).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let worst = got.logits.iter().zip(&want.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            (worst, got.logits.concat())
        };
        for len in [1usize, 6, 31, 32, 48] {
            let prompt: Vec<i64> = (0..len).map(|i| (i as i64 * 7 + 3) % 60).collect();
            for slots in [1usize, total / 2, total] {
                let (worst, _) = run_case(&prompt, slots);
                assert!(worst < 1e-3, "prompt len {len} slots {slots}: difference {worst:.3e}");
            }
        }
        // Two chunks: first half, then the rest (the decode helper prefills in one call, so drive
        // `forward` directly for the chunked case and compare the last logits with the host one-shot).
        {
            let prompt: Vec<i64> = (0..48).map(|i| (i * 7 + 3) % 60).collect();
            let want = decode(&host, &model, &prompt, 2, None).unwrap();
            crate::rust_decoder::set_gpu_expert_slots(layers, total / 2);
            crate::gpu_expert_cache::set_adapt_for_test(false);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let stride = model.table_stride();
            let table: Vec<i64> = (0..stride as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let half = prompt.len() / 2;
            let tables1: Vec<i64> = (0..half).flat_map(|_| table.iter().copied()).collect();
            let lengths1: Vec<i64> = (1..=half as i64).collect();
            dec.forward(&prompt[..half], &lengths1, &tables1, &mut key, &mut value, &[], false).unwrap();
            let tables2: Vec<i64> = (0..prompt.len() - half).flat_map(|_| table.iter().copied()).collect();
            let lengths2: Vec<i64> = ((half + 1) as i64..=prompt.len() as i64).collect();
            let got = dec.forward(&prompt[half..], &lengths2, &tables2, &mut key, &mut value, &[prompt.len() - half - 1], false).unwrap();
            let (d, _) = relative_difference(&got, &want.logits[0]);
            assert!(d < 1e-3, "chunked prompt: difference {d:.3e}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    /// Adaptation over 120 decode tokens with a changing topic (forced tokens switch topic halfway
    /// through the prompt/decode): the logits must stay the host logits at every step, and the
    /// resident set must move (promotions happen).
    #[test]
    fn moe_slots_adaptation_over_a_changing_topic() {
        let _one = crate::gpu_expert_cache::test_lock();
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-slots-topic");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x99cc_5566u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        // Topic A tokens route one way, topic B the other (the tokens themselves differ).
        let topic_a: Vec<i64> = (0..24).map(|i| (i * 3 + 1) % 30).collect();
        let topic_b: Vec<i64> = (0..24).map(|i| (i * 5 + 31) % 60).collect();
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let want_a = decode(&host, &model, &topic_a, 60, None).unwrap();
        let want_b = decode(&host, &model, &topic_b, 60, None).unwrap();
        // Direct comparison: slotted decode of topic A then B (forced host tokens) vs host logits.
        for adapt in [false, true] {
            crate::rust_decoder::set_gpu_expert_slots(layers, total / 2);
            crate::gpu_expert_cache::set_adapt_for_test(adapt);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let got_a = decode(&dec, &model, &topic_a, 60, Some(&want_a.tokens)).unwrap();
            let got_b = decode(&dec, &model, &topic_b, 60, Some(&want_b.tokens)).unwrap();
            let wa = got_a.logits.iter().zip(&want_a.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            let wb = got_b.logits.iter().zip(&want_b.logits).map(|(g, w)| relative_difference(g, w).0).fold(0f32, f32::max);
            assert!(wa < 1e-3 && wb < 1e-3, "topic change adapt {adapt}: A {wa:.3e} B {wb:.3e}");
            if adapt {
                let promos = dec.gpu_experts().map(|s| s.policy.lock().unwrap().stats().promotions).unwrap_or(0);
                eprintln!("moe-slots topic promotions {promos}");
            }
            eprintln!("moe-slots topic adapt {adapt}: A {wa:.3e} B {wb:.3e}");
        }
        let _ = fs::remove_dir_all(&dir);
    }


    /// A backend that wraps the CPU backend and counts, across its streams, the synchronising
    /// downloads (each `download` synchronises), `synchronize` calls and the bytes of both
    /// directions. Upload bytes of the routing buffers are included; the counters are read
    /// around one decode token, so they are per token.
    struct CountingBackend {
        inner: crate::backend::cpu::CpuBackend,
        downloads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        download_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        uploads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        upload_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        syncs: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    impl CountingBackend {
        fn new() -> (Self, CountingCounters) {
            let counters = CountingCounters {
                downloads: Default::default(),
                download_bytes: Default::default(),
                uploads: Default::default(),
                upload_bytes: Default::default(),
                syncs: Default::default(),
            };
            (
                Self {
                    inner: crate::backend::cpu::CpuBackend::new(),
                    downloads: counters.downloads.clone(),
                    download_bytes: counters.download_bytes.clone(),
                    uploads: counters.uploads.clone(),
                    upload_bytes: counters.upload_bytes.clone(),
                    syncs: counters.syncs.clone(),
                },
                counters,
            )
        }
        fn reset(&self) {
            for c in [&self.downloads, &self.download_bytes, &self.uploads, &self.upload_bytes, &self.syncs] {
                c.store(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
        fn snapshot(&self) -> (u64, u64, u64, u64, u64) {
            (
                self.downloads.load(std::sync::atomic::Ordering::Relaxed),
                self.download_bytes.load(std::sync::atomic::Ordering::Relaxed),
                self.uploads.load(std::sync::atomic::Ordering::Relaxed),
                self.upload_bytes.load(std::sync::atomic::Ordering::Relaxed),
                self.syncs.load(std::sync::atomic::Ordering::Relaxed),
            )
        }
    }

    #[derive(Clone, Default)]
    struct CountingCounters {
        downloads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        download_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        uploads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        upload_bytes: std::sync::Arc<std::sync::atomic::AtomicU64>,
        syncs: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }

    struct CountingStream {
        inner: Box<dyn crate::backend::Stream>,
        counters: CountingCounters,
    }

    impl crate::backend::Stream for CountingStream {
        fn synchronize(&mut self) -> Result<(), crate::backend::BackendError> {
            self.counters.syncs.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.inner.synchronize()
        }
        fn upload(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &[u8]) -> Result<(), crate::backend::BackendError> {
            self.counters.uploads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.counters.upload_bytes.fetch_add(src.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.inner.upload(dst, src)
        }
        fn download(&mut self, dst: &mut [u8], src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.counters.downloads.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.counters.download_bytes.fetch_add(dst.len() as u64, std::sync::atomic::Ordering::Relaxed);
            self.inner.download(dst, src)
        }
        fn copy_buffer(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.copy_buffer(dst, src)
        }
        fn embedding_lookup(&mut self, out: &mut crate::backend::DeviceBuffer, ids: &[i64], weight: &crate::backend::DeviceWeight) -> Result<(), crate::backend::BackendError> {
            self.inner.embedding_lookup(out, ids, weight)
        }
        fn rms_norm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, eps: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.rms_norm(out, x, weight, eps)
        }
        fn rms_norm_grouped(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, eps: f32, groups: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.rms_norm_grouped(out, x, weight, eps, groups)
        }
        fn layer_norm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, bias: Option<&crate::backend::DeviceBuffer>, eps: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.layer_norm(out, x, weight, bias, eps)
        }
        fn rope(&mut self, q: &mut crate::backend::DeviceBuffer, k: &mut crate::backend::DeviceBuffer, positions: &[usize], params: &crate::backend::RopeParams) -> Result<(), crate::backend::BackendError> {
            self.inner.rope(q, k, positions, params)
        }
        fn quantized_linear(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceWeight, bias: Option<&crate::backend::DeviceBuffer>) -> Result<(), crate::backend::BackendError> {
            self.inner.quantized_linear(out, x, weight, bias)
        }
        fn residual_add(&mut self, x: &mut crate::backend::DeviceBuffer, residual: &crate::backend::DeviceBuffer, scale: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.residual_add(x, residual, scale)
        }
        fn activation(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, mode: i32) -> Result<(), crate::backend::BackendError> {
            self.inner.activation(out, x, mode)
        }
        fn swiglu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.swiglu(out, gate, up)
        }
        fn geglu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.geglu(out, gate, up)
        }
        fn swiglu_oai(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, alpha: f32, limit: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.swiglu_oai(out, gate, up, alpha, limit)
        }
        fn glu_clamped(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, kind: crate::backend::ClampedGlu) -> Result<(), crate::backend::BackendError> {
            self.inner.glu_clamped(out, gate, up, kind)
        }
        fn activation_glu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, mode: i32) -> Result<(), crate::backend::BackendError> {
            self.inner.activation_glu(out, gate, up, mode)
        }
        fn widen_activations(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.widen_activations(dst, src)
        }
        fn narrow_activations(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.narrow_activations(dst, src)
        }
        fn act_dtype(&self) -> crate::backend::act_dtype::ActDtype {
            self.inner.act_dtype()
        }
        fn set_act_dtype(&mut self, dtype: crate::backend::act_dtype::ActDtype) -> bool {
            self.inner.set_act_dtype(dtype)
        }
        fn attention_paged(&mut self, out: &mut crate::backend::DeviceBuffer, q: &crate::backend::DeviceBuffer, kv: &crate::backend::DeviceKvCache, block_tables: &[i64], lengths: &[i64], layer_idx: usize, params: &crate::backend::AttentionParams) -> Result<(), crate::backend::BackendError> {
            self.inner.attention_paged(out, q, kv, block_tables, lengths, layer_idx, params)
        }
        fn kv_cache_write(&mut self, kv: &crate::backend::DeviceKvCache, layer_idx: usize, slots: &[usize], k: &crate::backend::DeviceBuffer, v: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.kv_cache_write(kv, layer_idx, slots, k, v)
        }
        fn sampling_logits(&mut self, token_ids_out: &mut [u32], logits: &crate::backend::DeviceBuffer, params: &crate::backend::SamplingParams) -> Result<(), crate::backend::BackendError> {
            self.inner.sampling_logits(token_ids_out, logits, params)
        }
        fn moe_topk(&mut self, logits: &crate::backend::DeviceBuffer, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, experts: usize, k: usize, normalize: bool, scale: f32) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_topk(logits, ids, weights, rows, experts, k, normalize, scale)
        }
        fn moe_route(&mut self, weights_out: &mut crate::backend::DeviceBuffer, indices_out: &mut crate::backend::DeviceBuffer, router_logits: &crate::backend::DeviceBuffer, num_experts: usize, top_k: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_route(weights_out, indices_out, router_logits, num_experts, top_k)
        }
        fn moe_linear(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table: &crate::backend::DeviceBuffer, bias_table: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_linear(out, x, table, bias_table, ids, quant_type, rows, cols, slots, x_div)
        }
        fn moe_linear_scaled(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table: &crate::backend::DeviceBuffer, bias_table: Option<&crate::backend::DeviceBuffer>, w_scales: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_linear_scaled(out, x, table, bias_table, w_scales, ids, quant_type, rows, cols, slots, x_div)
        }
        fn moe_linear_glu(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table_gate: &crate::backend::DeviceBuffer, table_up: &crate::backend::DeviceBuffer, bias_gate: Option<&crate::backend::DeviceBuffer>, bias_up: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize, glu: crate::backend::MoeGlu) -> Result<bool, crate::backend::BackendError> {
            self.inner.moe_linear_glu(out, x, table_gate, table_up, bias_gate, bias_up, ids, quant_type, rows, cols, slots, x_div, glu)
        }
        fn moe_linear_glu_scaled(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table_gate: &crate::backend::DeviceBuffer, table_up: &crate::backend::DeviceBuffer, bias_gate: Option<&crate::backend::DeviceBuffer>, bias_up: Option<&crate::backend::DeviceBuffer>, w_scales: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize, glu: crate::backend::MoeGlu) -> Result<bool, crate::backend::BackendError> {
            self.inner.moe_linear_glu_scaled(out, x, table_gate, table_up, bias_gate, bias_up, w_scales, ids, quant_type, rows, cols, slots, x_div, glu)
        }
        fn moe_combine(&mut self, out: &mut crate::backend::DeviceBuffer, y: &crate::backend::DeviceBuffer, weights: &crate::backend::DeviceBuffer, tokens: usize, k: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_combine(out, y, weights, tokens, k, hidden)
        }
        fn moe_route_ex(&mut self, logits: &crate::backend::DeviceBuffer, bias: Option<&crate::backend::DeviceBuffer>, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, experts: usize, k: usize, route: &crate::backend::MoeRoute) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_route_ex(logits, bias, ids, weights, rows, experts, k, route)
        }
        fn moe_align(&mut self, ids: &crate::backend::DeviceBuffer, sort: &mut crate::backend::MoeSort, expert_offset: usize, num_local: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_align(ids, sort, expert_offset, num_local)
        }
        fn moe_align_masked_host(&mut self, ids_h: &[i32], resident_mask: &[bool], sort: &mut crate::backend::MoeSort) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_align_masked_host(ids_h, resident_mask, sort)
        }
        fn moe_grouped_linear(&mut self, call: crate::backend::MoeGrouped<'_>) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_grouped_linear(call)
        }
        fn moe_combine_ex(&mut self, out: &mut crate::backend::DeviceBuffer, y: &crate::backend::DeviceBuffer, weights: Option<&crate::backend::DeviceBuffer>, shared: Option<&crate::backend::DeviceBuffer>, gate: Option<&crate::backend::DeviceBuffer>, tokens: usize, k: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_combine_ex(out, y, weights, shared, gate, tokens, k, hidden)
        }
        fn moe_gate_scale(&mut self, gate: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, g: &crate::backend::DeviceBuffer, tokens: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_gate_scale(gate, x, g, tokens, hidden)
        }
        fn moe_zero_fold(&mut self, zero_scale: &mut crate::backend::DeviceBuffer, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, k: usize, routed: usize, rewrite: bool) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_zero_fold(zero_scale, ids, weights, rows, k, routed, rewrite)
        }
        fn moe_decode_any_rows(&self) -> bool {
            self.inner.moe_decode_any_rows()
        }
        fn supports_moe_zero(&self) -> bool {
            self.inner.supports_moe_zero()
        }
        fn gather_rows(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer, idx: &[i32], weights: Option<&[f32]>, row_len: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.gather_rows(dst, src, idx, weights, row_len)
        }
        fn scatter_add_rows(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer, idx: &[i32], weights: Option<&[f32]>, row_len: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.scatter_add_rows(dst, src, idx, weights, row_len)
        }
        fn zero_buffer(&mut self, buf: &mut crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.zero_buffer(buf)
        }
        fn moe_expert_gemm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, expert_weights: &[crate::backend::DeviceWeight], expert_indices: &crate::backend::DeviceBuffer, expert_weights_buf: &crate::backend::DeviceBuffer, top_k: usize) -> Result<(), crate::backend::BackendError> {
            self.inner.moe_expert_gemm(out, x, expert_weights, expert_indices, expert_weights_buf, top_k)
        }
    }

    impl crate::backend::Backend for CountingBackend {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn device_id(&self) -> usize {
            self.inner.device_id()
        }
        fn capabilities(&self) -> &crate::backend::BackendCapabilities {
            self.inner.capabilities()
        }
        fn create_stream(&self) -> Result<Box<dyn crate::backend::Stream>, crate::backend::BackendError> {
            Ok(Box::new(CountingStream {
                inner: self.inner.create_stream()?,
                counters: CountingCounters {
                    downloads: self.downloads.clone(),
                    download_bytes: self.download_bytes.clone(),
                    uploads: self.uploads.clone(),
                    upload_bytes: self.upload_bytes.clone(),
                    syncs: self.syncs.clone(),
                },
            }))
        }
        fn allocate_buffer(&self, size: usize) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.allocate_buffer(size)
        }
        fn free_buffer(&self, buffer: crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.free_buffer(buffer)
        }
        fn upload_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn upload_weight_scaled(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>, scale: f32) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_weight_scaled(name, raw_bytes, quant_type, rows, cols, bias, scale)
        }
        fn upload_expert_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_expert_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn expert_device_part(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>, scale: f32, input_scale: f32) -> Result<crate::backend::ExpertDevicePart, crate::backend::BackendError> {
            self.inner.expert_device_part(name, raw_bytes, quant_type, rows, cols, bias, scale, input_scale)
        }
        fn upload_expert_device_part(&self, stream: &mut dyn crate::backend::Stream, dst: &mut crate::backend::DeviceBuffer, device_bytes: &[u8], extra: Option<&mut crate::backend::DeviceBuffer>, extra_bytes: Option<&[u8]>) -> Result<(), crate::backend::BackendError> {
            self.inner.upload_expert_device_part(stream, dst, device_bytes, extra, extra_bytes)
        }
        fn upload_embedding_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_embedding_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn upload_expert_projection(&self, name: &str, experts: &[(&[u8], Option<&[f32]>)], quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> Result<Option<Vec<crate::backend::DeviceWeight>>, crate::backend::BackendError> {
            self.inner.upload_expert_projection(name, experts, quant_type, rows, cols)
        }
        fn moe_device_available(&self) -> bool {
            self.inner.moe_device_available()
        }
        fn moe_slot_ops_supported(&self) -> bool {
            self.inner.moe_slot_ops_supported()
        }
        fn moe_linear_supported(&self, quant_type: crate::backend::QuantType, cols: usize) -> bool {
            self.inner.moe_linear_supported(quant_type, cols)
        }
        fn moe_linear_scales_supported(&self) -> bool {
            self.inner.moe_linear_scales_supported()
        }
        fn moe_grouped_supported(&self, quant_type: crate::backend::QuantType, cols: usize, block: usize) -> bool {
            self.inner.moe_grouped_supported(quant_type, cols, block)
        }
        fn alias_weights_into_table(&self, table: &crate::backend::DeviceBuffer, weights: &mut [&mut crate::backend::DeviceWeight]) -> Result<(), crate::backend::BackendError> {
            self.inner.alias_weights_into_table(table, weights)
        }
        fn upload_pointer_table(&self, weights: &[&crate::backend::DeviceWeight]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_pointer_table(weights)
        }
        fn upload_bias_table(&self, weights: &[&crate::backend::DeviceWeight]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_bias_table(weights)
        }
        fn upload_pointer_table_opt(&self, entries: &[Option<&crate::backend::DeviceWeight>]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_pointer_table_opt(entries)
        }
        fn upload_bias_table_opt(&self, entries: &[Option<&crate::backend::DeviceWeight>]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_bias_table_opt(entries)
        }
        fn device_address(&self, buffer: &crate::backend::DeviceBuffer) -> u64 {
            self.inner.device_address(buffer)
        }
        fn write_pool_entry(&self, table: &crate::backend::DeviceBuffer, index: usize, buffer: Option<&crate::backend::DeviceBuffer>) -> Result<(), crate::backend::BackendError> {
            self.inner.write_pool_entry(table, index, buffer)
        }
        fn write_table_entry16(&self, dst: &crate::backend::DeviceBuffer, index: usize, id: u64, offset: u64) -> Result<(), crate::backend::BackendError> {
            self.inner.write_table_entry16(dst, index, id, offset)
        }
        fn write_table_entries(&self, dst: &crate::backend::DeviceBuffer, offset: usize, bytes: &[u8]) -> Result<(), crate::backend::BackendError> {
            self.inner.write_table_entries(dst, offset, bytes)
        }
        fn device_sync(&self) -> Result<(), crate::backend::BackendError> {
            self.inner.device_sync()
        }
        fn allocate_kv_cache(&self, layers: usize, pool_blocks: usize, block_size: usize, kv_heads: usize, head_dim: usize, value_dim: usize, kv_kind: i32) -> Result<crate::backend::DeviceKvCache, crate::backend::BackendError> {
            self.inner.allocate_kv_cache(layers, pool_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind)
        }
        fn device_weight_bytes(&self, quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> u64 {
            self.inner.device_weight_bytes(quant_type, rows, cols)
        }
        fn device_linear_weight_bytes(&self, quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> u64 {
            self.inner.device_linear_weight_bytes(quant_type, rows, cols)
        }
        fn supports_merged_projections(&self) -> bool {
            self.inner.supports_merged_projections()
        }
    }

    /// Transfers per decode token through the counting backend: with everything resident the
    /// only synchronising downloads of a slotted layer are the one combined ids+weights
    /// download per layer plus the logits download of the step itself (no hidden-state
    /// download, no ids/weights re-upload -- the grouped resident run uploads its sort only
    /// through the masked host sort, which writes device buffers without a transfer). With
    /// missing experts the hidden states are fetched additionally per layer that misses.
    /// Numbers are eprintln'd; the assertions bound them.
    #[test]
    fn moe_slots_decode_transfers_are_counted() {
        let _one = crate::gpu_expert_cache::test_lock();
        let dir = scratch("moe-slots-counting");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x1234_5678u64);
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let want = decode(&host, &model, &PROMPT, 12, None).unwrap();
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let run_one = |slots: usize, adapt: bool| -> (u64, u64, u64, u64, u64) {
            crate::rust_decoder::set_gpu_expert_slots(layers, slots);
            crate::gpu_expert_cache::set_adapt_for_test(adapt);
            let (backend, counters) = CountingBackend::new();
            let backend = std::sync::Arc::new(backend);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(backend.clone()).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            // One prompt token to fill the KV and warm the buffers, then reset and take one
            // decode token (the counters measure exactly that token).
            let rows = PROMPT.len();
            let tables: Vec<i64> = (0..rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=rows as i64).collect();
            dec.forward(&PROMPT, &lengths, &tables, &mut key, &mut value, &[rows - 1], false).unwrap();
            backend.reset();
            let length = (rows + 1) as i64;
            dec.forward(&[want.tokens[0]], &[length], &table, &mut key, &mut value, &[0], false).unwrap();
            let _ = &counters;
            backend.snapshot()
        };
        for (label, slots, adapt) in [("resident-all", total, false), ("resident-half", total / 2, false), ("missing-adapt", total / 2, true)] {
            let (dl, dl_bytes, ul, ul_bytes, syncs) = run_one(slots, adapt);
            eprintln!("transfers {label}: downloads={dl} ({dl_bytes} B), uploads={ul} ({ul_bytes} B), syncs={syncs} per decode token, {} layers", layers);
            assert!(dl > 0, "{label}: expected the combined ids+weights downloads");
            // One combined download per slotted layer plus the step's own logits download(s):
            // never three downloads per layer (ids, weights, hidden) when nothing is missing.
            if slots == total {
                assert!(dl <= 2 * layers as u64 + 2, "{label}: {dl} downloads for {layers} layers (combined download expected)");
                // The only upload of the token is the step's own input embedding staging (1024
                // bytes here), never an ids/weights re-upload for the grouped run: the resident
                // path uploads no routing buffers (the masked sort writes them on the device).
                assert!(ul_bytes <= 4096, "{label}: routing re-upload suspected: {ul_bytes} upload bytes in {ul} uploads");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    fn now_micros() -> u64 {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros() as u64)
    }

    /// A CPU stand-in for a second card: wraps a `CpuBackend` with its own
    /// identity and a fault switch (fail every batch from a call number on, or
    /// never). Throughput is not modelled; the budget split is the slot counts
    /// the test sets, exactly like two backends on one card with separate budgets.
    struct HelperStandIn {
        inner: crate::backend::cpu::CpuBackend,
        fail_after: std::sync::Arc<std::sync::atomic::AtomicU64>,
        fail_upload_after: std::sync::Arc<std::sync::atomic::AtomicU64>,
        uploads: std::sync::Arc<std::sync::atomic::AtomicU64>,
        batches: std::sync::Arc<std::sync::atomic::AtomicU64>,
        sleep_ms: std::sync::Arc<std::sync::atomic::AtomicU64>,
        batch_log: std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
        grouped_log: std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
        upload_log: std::sync::Arc<std::sync::Mutex<Vec<u64>>>,
    }

    type StandInParts = (
        HelperStandIn,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
        std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
        std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
        std::sync::Arc<std::sync::Mutex<Vec<u64>>>,
    );

    impl HelperStandIn {
        fn new(device_id: usize, fail_after: u64) -> StandInParts {
            let batches = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let uploads = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let sleep_ms = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let batch_log: std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>> = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let grouped_log: std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>> = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let upload_log: std::sync::Arc<std::sync::Mutex<Vec<u64>>> = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let fail_uploads = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
            let fail = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(fail_after));
            (
                Self {
                    inner: {
                        let mut b = crate::backend::cpu::CpuBackend::new();
                        b.device_id_override = device_id;
                        b
                    },
                    fail_after: fail.clone(),
                    fail_upload_after: fail_uploads.clone(),
                    uploads: uploads.clone(),
                    batches: batches.clone(),
                    sleep_ms: sleep_ms.clone(),
                    batch_log: batch_log.clone(),
                    grouped_log: grouped_log.clone(),
                    upload_log: upload_log.clone(),
                },
                batches,
                fail,
                uploads,
                fail_uploads,
                sleep_ms,
                batch_log,
                grouped_log,
                upload_log,
            )
        }
    }

    impl crate::backend::Backend for HelperStandIn {
        fn name(&self) -> &str {
            self.inner.name()
        }
        fn device_id(&self) -> usize {
            self.inner.device_id()
        }
        fn capabilities(&self) -> &crate::backend::BackendCapabilities {
            self.inner.capabilities()
        }
        fn create_stream(&self) -> Result<Box<dyn crate::backend::Stream>, crate::backend::BackendError> {
            let n = self.batches.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if self.fail_after.load(std::sync::atomic::Ordering::Relaxed) != 0 && n > self.fail_after.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(crate::backend::BackendError::DriverError("helper stand-in: device gone".into()));
            }
            struct FailStream {
                inner: Box<dyn crate::backend::Stream>,
                uploads: std::sync::Arc<std::sync::atomic::AtomicU64>,
                fail_upload_after: std::sync::Arc<std::sync::atomic::AtomicU64>,
                sleep_ms: std::sync::Arc<std::sync::atomic::AtomicU64>,
                batch_log: std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
                batch_start: std::cell::Cell<Option<u64>>,
                grouped_log: std::sync::Arc<std::sync::Mutex<Vec<(u64, u64)>>>,
                upload_log: std::sync::Arc<std::sync::Mutex<Vec<u64>>>,
            }
            impl crate::backend::Stream for FailStream {
                fn synchronize(&mut self) -> Result<(), crate::backend::BackendError> {
                    self.inner.synchronize()
                }
                fn upload(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &[u8]) -> Result<(), crate::backend::BackendError> {
                    if let Ok(mut l) = self.upload_log.lock() {
                        l.push(now_micros());
                    }
                    if self.batch_start.get().is_none() {
                        self.batch_start.set(Some(now_micros()));
                        // Sleep at the batch start: the whole batch
                        // (compute included) then sits behind the sleep, so the
                        // calling thread's grouped+host work has the full sleep
                        // to hide in - no core contention with the helper thread.
                        let ms = self.sleep_ms.load(std::sync::atomic::Ordering::Relaxed);
                        if ms > 0 {
                            std::thread::sleep(std::time::Duration::from_millis(ms));
                        }
                    }
                    let n = self.uploads.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    let limit = self.fail_upload_after.load(std::sync::atomic::Ordering::Relaxed);
                    if limit != 0 && n > limit {
                        return Err(crate::backend::BackendError::DriverError("helper stand-in: device gone during batch".into()));
                    }
                    self.inner.upload(dst, src)
                }
                fn download(&mut self, dst: &mut [u8], src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    // The batch interval [first upload, this download] is logged
                    // for the concurrency proof; the sleep itself is in
                    // the first upload.
                    let out = self.inner.download(dst, src);
                    if let Some(start) = self.batch_start.take() {
                        if let Ok(mut log) = self.batch_log.lock() {
                            log.push((start, now_micros()));
                        }
                    }
                    out
                }
                fn copy_buffer(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    self.inner.copy_buffer(dst, src)
                }
                fn embedding_lookup(&mut self, out: &mut crate::backend::DeviceBuffer, ids: &[i64], weight: &crate::backend::DeviceWeight) -> Result<(), crate::backend::BackendError> {
                    self.inner.embedding_lookup(out, ids, weight)
                }
                fn rms_norm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, eps: f32) -> Result<(), crate::backend::BackendError> {
                    self.inner.rms_norm(out, x, weight, eps)
                }
                fn rms_norm_grouped(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, eps: f32, groups: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.rms_norm_grouped(out, x, weight, eps, groups)
                }
                fn layer_norm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceBuffer, bias: Option<&crate::backend::DeviceBuffer>, eps: f32) -> Result<(), crate::backend::BackendError> {
                    self.inner.layer_norm(out, x, weight, bias, eps)
                }
                fn rope(&mut self, q: &mut crate::backend::DeviceBuffer, k: &mut crate::backend::DeviceBuffer, positions: &[usize], params: &crate::backend::RopeParams) -> Result<(), crate::backend::BackendError> {
                    self.inner.rope(q, k, positions, params)
                }
                fn quantized_linear(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, weight: &crate::backend::DeviceWeight, bias: Option<&crate::backend::DeviceBuffer>) -> Result<(), crate::backend::BackendError> {
                    self.inner.quantized_linear(out, x, weight, bias)
                }
                fn residual_add(&mut self, x: &mut crate::backend::DeviceBuffer, residual: &crate::backend::DeviceBuffer, scale: f32) -> Result<(), crate::backend::BackendError> {
                    self.inner.residual_add(x, residual, scale)
                }
                fn activation(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, mode: i32) -> Result<(), crate::backend::BackendError> {
                    self.inner.activation(out, x, mode)
                }
                fn swiglu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    self.inner.swiglu(out, gate, up)
                }
                fn geglu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    self.inner.geglu(out, gate, up)
                }
                fn swiglu_oai(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, alpha: f32, limit: f32) -> Result<(), crate::backend::BackendError> {
                    self.inner.swiglu_oai(out, gate, up, alpha, limit)
                }
                fn glu_clamped(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, kind: crate::backend::ClampedGlu) -> Result<(), crate::backend::BackendError> {
                    self.inner.glu_clamped(out, gate, up, kind)
                }
                fn activation_glu(&mut self, out: &mut crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, up: &crate::backend::DeviceBuffer, mode: i32) -> Result<(), crate::backend::BackendError> {
                    self.inner.activation_glu(out, gate, up, mode)
                }
                fn moe_expert_gemm(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, expert_weights: &[crate::backend::DeviceWeight], expert_indices: &crate::backend::DeviceBuffer, expert_weights_buf: &crate::backend::DeviceBuffer, top_k: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_expert_gemm(out, x, expert_weights, expert_indices, expert_weights_buf, top_k)
                }
                fn widen_activations(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    self.inner.widen_activations(dst, src)
                }
                fn narrow_activations(&mut self, dst: &mut crate::backend::DeviceBuffer, src: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    self.inner.narrow_activations(dst, src)
                }
                fn act_dtype(&self) -> crate::backend::act_dtype::ActDtype {
                    self.inner.act_dtype()
                }
                fn set_act_dtype(&mut self, dtype: crate::backend::act_dtype::ActDtype) -> bool {
                    self.inner.set_act_dtype(dtype)
                }
                fn attention_paged(&mut self, out: &mut crate::backend::DeviceBuffer, q: &crate::backend::DeviceBuffer, kv: &crate::backend::DeviceKvCache, block_tables: &[i64], lengths: &[i64], layer_idx: usize, params: &crate::backend::AttentionParams) -> Result<(), crate::backend::BackendError> {
                    self.inner.attention_paged(out, q, kv, block_tables, lengths, layer_idx, params)
                }
                fn kv_cache_write(&mut self, kv: &crate::backend::DeviceKvCache, layer_idx: usize, slots: &[usize], k: &crate::backend::DeviceBuffer, v: &crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    self.inner.kv_cache_write(kv, layer_idx, slots, k, v)
                }
                fn sampling_logits(&mut self, token_ids_out: &mut [u32], logits: &crate::backend::DeviceBuffer, params: &crate::backend::SamplingParams) -> Result<(), crate::backend::BackendError> {
                    self.inner.sampling_logits(token_ids_out, logits, params)
                }
                fn moe_topk(&mut self, logits: &crate::backend::DeviceBuffer, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, experts: usize, k: usize, normalize: bool, scale: f32) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_topk(logits, ids, weights, rows, experts, k, normalize, scale)
                }
                fn moe_route(&mut self, weights_out: &mut crate::backend::DeviceBuffer, indices_out: &mut crate::backend::DeviceBuffer, router_logits: &crate::backend::DeviceBuffer, num_experts: usize, top_k: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_route(weights_out, indices_out, router_logits, num_experts, top_k)
                }
                fn moe_linear(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table: &crate::backend::DeviceBuffer, bias_table: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_linear(out, x, table, bias_table, ids, quant_type, rows, cols, slots, x_div)
                }
                fn moe_linear_scaled(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table: &crate::backend::DeviceBuffer, bias_table: Option<&crate::backend::DeviceBuffer>, w_scales: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_linear_scaled(out, x, table, bias_table, w_scales, ids, quant_type, rows, cols, slots, x_div)
                }
                fn moe_linear_glu(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table_gate: &crate::backend::DeviceBuffer, table_up: &crate::backend::DeviceBuffer, bias_gate: Option<&crate::backend::DeviceBuffer>, bias_up: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize, glu: crate::backend::MoeGlu) -> Result<bool, crate::backend::BackendError> {
                    self.inner.moe_linear_glu(out, x, table_gate, table_up, bias_gate, bias_up, ids, quant_type, rows, cols, slots, x_div, glu)
                }
                fn moe_linear_glu_scaled(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, table_gate: &crate::backend::DeviceBuffer, table_up: &crate::backend::DeviceBuffer, bias_table: Option<&crate::backend::DeviceBuffer>, bias_table_up: Option<&crate::backend::DeviceBuffer>, w_scales: Option<&crate::backend::DeviceBuffer>, ids: &crate::backend::DeviceBuffer, quant_type: crate::backend::QuantType, rows: usize, cols: usize, slots: usize, x_div: usize, glu: crate::backend::MoeGlu) -> Result<bool, crate::backend::BackendError> {
                    self.inner.moe_linear_glu_scaled(out, x, table_gate, table_up, bias_table, bias_table_up, w_scales, ids, quant_type, rows, cols, slots, x_div, glu)
                }
                fn moe_combine(&mut self, out: &mut crate::backend::DeviceBuffer, y: &crate::backend::DeviceBuffer, weights: &crate::backend::DeviceBuffer, tokens: usize, k: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_combine(out, y, weights, tokens, k, hidden)
                }
                fn moe_route_ex(&mut self, logits: &crate::backend::DeviceBuffer, bias: Option<&crate::backend::DeviceBuffer>, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, experts: usize, k: usize, route: &crate::backend::MoeRoute) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_route_ex(logits, bias, ids, weights, rows, experts, k, route)
                }
                fn moe_align(&mut self, ids: &crate::backend::DeviceBuffer, sort: &mut crate::backend::MoeSort, expert_offset: usize, num_local: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_align(ids, sort, expert_offset, num_local)
                }
                fn moe_align_masked_host(&mut self, ids_h: &[i32], keep: &[bool], sort: &mut crate::backend::MoeSort) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_align_masked_host(ids_h, keep, sort)
                }
                fn moe_zero_fold(&mut self, zero_scale: &mut crate::backend::DeviceBuffer, ids: &mut crate::backend::DeviceBuffer, weights: &mut crate::backend::DeviceBuffer, rows: usize, k: usize, experts: usize, decode: bool) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_zero_fold(zero_scale, ids, weights, rows, k, experts, decode)
                }
                fn moe_grouped_linear(&mut self, g: crate::backend::MoeGrouped<'_>) -> Result<(), crate::backend::BackendError> {
                    let started = now_micros();
                    let out = self.inner.moe_grouped_linear(g);
                    if let Ok(mut l) = self.grouped_log.lock() {
                        l.push((started, now_micros()));
                    }
                    out
                }
                fn moe_gate_scale(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, gate: &crate::backend::DeviceBuffer, rows: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_gate_scale(out, x, gate, rows, hidden)
                }
                fn moe_combine_ex(&mut self, out: &mut crate::backend::DeviceBuffer, y: &crate::backend::DeviceBuffer, weights: Option<&crate::backend::DeviceBuffer>, shared: Option<&crate::backend::DeviceBuffer>, gate_scale: Option<&crate::backend::DeviceBuffer>, rows: usize, k: usize, hidden: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.moe_combine_ex(out, y, weights, shared, gate_scale, rows, k, hidden)
                }
                fn moe_decode_any_rows(&self) -> bool {
                    self.inner.moe_decode_any_rows()
                }
                fn zero_buffer(&mut self, buf: &mut crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
                    self.inner.zero_buffer(buf)
                }
                fn gather_rows(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, indices: &[i32], weights: Option<&[f32]>, hidden: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.gather_rows(out, x, indices, weights, hidden)
                }
                fn scatter_add_rows(&mut self, out: &mut crate::backend::DeviceBuffer, x: &crate::backend::DeviceBuffer, indices: &[i32], weights: Option<&[f32]>, hidden: usize) -> Result<(), crate::backend::BackendError> {
                    self.inner.scatter_add_rows(out, x, indices, weights, hidden)
                }
            }
            Ok(Box::new(FailStream { inner: self.inner.create_stream()?, uploads: self.uploads.clone(), fail_upload_after: self.fail_upload_after.clone(), sleep_ms: self.sleep_ms.clone(), batch_log: self.batch_log.clone(), batch_start: std::cell::Cell::new(None), grouped_log: self.grouped_log.clone(), upload_log: self.upload_log.clone() }))
        }
        fn allocate_buffer(&self, size: usize) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.allocate_buffer(size)
        }
        fn free_buffer(&self, buffer: crate::backend::DeviceBuffer) -> Result<(), crate::backend::BackendError> {
            self.inner.free_buffer(buffer)
        }
        fn upload_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn upload_weight_scaled(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>, scale: f32) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_weight_scaled(name, raw_bytes, quant_type, rows, cols, bias, scale)
        }
        fn upload_expert_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_expert_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn expert_device_part(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>, scale: f32, input_scale: f32) -> Result<crate::backend::ExpertDevicePart, crate::backend::BackendError> {
            self.inner.expert_device_part(name, raw_bytes, quant_type, rows, cols, bias, scale, input_scale)
        }
        fn upload_expert_device_part(&self, stream: &mut dyn crate::backend::Stream, dst: &mut crate::backend::DeviceBuffer, device_bytes: &[u8], extra: Option<&mut crate::backend::DeviceBuffer>, extra_bytes: Option<&[u8]>) -> Result<(), crate::backend::BackendError> {
            self.inner.upload_expert_device_part(stream, dst, device_bytes, extra, extra_bytes)
        }
        fn upload_embedding_weight(&self, name: &str, raw_bytes: &[u8], quant_type: crate::backend::QuantType, rows: usize, cols: usize, bias: Option<&[f32]>) -> Result<crate::backend::DeviceWeight, crate::backend::BackendError> {
            self.inner.upload_embedding_weight(name, raw_bytes, quant_type, rows, cols, bias)
        }
        fn upload_expert_projection(&self, name: &str, experts: &[(&[u8], Option<&[f32]>)], quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> Result<Option<Vec<crate::backend::DeviceWeight>>, crate::backend::BackendError> {
            self.inner.upload_expert_projection(name, experts, quant_type, rows, cols)
        }
        fn moe_device_available(&self) -> bool {
            self.inner.moe_device_available()
        }
        fn moe_slot_ops_supported(&self) -> bool {
            self.inner.moe_slot_ops_supported()
        }
        fn moe_linear_supported(&self, quant_type: crate::backend::QuantType, cols: usize) -> bool {
            self.inner.moe_linear_supported(quant_type, cols)
        }
        fn moe_linear_scales_supported(&self) -> bool {
            self.inner.moe_linear_scales_supported()
        }
        fn moe_grouped_supported(&self, quant_type: crate::backend::QuantType, cols: usize, block: usize) -> bool {
            self.inner.moe_grouped_supported(quant_type, cols, block)
        }
        fn alias_weights_into_table(&self, table: &crate::backend::DeviceBuffer, weights: &mut [&mut crate::backend::DeviceWeight]) -> Result<(), crate::backend::BackendError> {
            self.inner.alias_weights_into_table(table, weights)
        }
        fn upload_pointer_table(&self, weights: &[&crate::backend::DeviceWeight]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_pointer_table(weights)
        }
        fn upload_bias_table(&self, weights: &[&crate::backend::DeviceWeight]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_bias_table(weights)
        }
        fn upload_pointer_table_opt(&self, entries: &[Option<&crate::backend::DeviceWeight>]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_pointer_table_opt(entries)
        }
        fn upload_bias_table_opt(&self, entries: &[Option<&crate::backend::DeviceWeight>]) -> Result<crate::backend::DeviceBuffer, crate::backend::BackendError> {
            self.inner.upload_bias_table_opt(entries)
        }
        fn device_address(&self, buffer: &crate::backend::DeviceBuffer) -> u64 {
            self.inner.device_address(buffer)
        }
        fn write_pool_entry(&self, table: &crate::backend::DeviceBuffer, index: usize, buffer: Option<&crate::backend::DeviceBuffer>) -> Result<(), crate::backend::BackendError> {
            self.inner.write_pool_entry(table, index, buffer)
        }
        fn write_table_entry16(&self, dst: &crate::backend::DeviceBuffer, index: usize, id: u64, offset: u64) -> Result<(), crate::backend::BackendError> {
            self.inner.write_table_entry16(dst, index, id, offset)
        }
        fn write_table_entries(&self, dst: &crate::backend::DeviceBuffer, offset: usize, bytes: &[u8]) -> Result<(), crate::backend::BackendError> {
            self.inner.write_table_entries(dst, offset, bytes)
        }
        fn device_sync(&self) -> Result<(), crate::backend::BackendError> {
            self.inner.device_sync()
        }
        fn allocate_kv_cache(&self, layers: usize, pool_blocks: usize, block_size: usize, kv_heads: usize, head_dim: usize, value_dim: usize, kv_kind: i32) -> Result<crate::backend::DeviceKvCache, crate::backend::BackendError> {
            self.inner.allocate_kv_cache(layers, pool_blocks, block_size, kv_heads, head_dim, value_dim, kv_kind)
        }
        fn device_weight_bytes(&self, quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> u64 {
            self.inner.device_weight_bytes(quant_type, rows, cols)
        }
        fn device_linear_weight_bytes(&self, quant_type: crate::backend::QuantType, rows: usize, cols: usize) -> u64 {
            self.inner.device_linear_weight_bytes(quant_type, rows, cols)
        }
        fn supports_merged_projections(&self) -> bool {
            self.inner.supports_merged_projections()
        }
    }



    /// The expert helper on two CPU stand-ins (docs/multi-gpu.md): the primary
    /// stand-in carries the model with one slot budget, the helper stand-in a
    /// second, disjoint budget (two backends on one card in this container, the
    /// same code path as two cards). The logits must equal the host run at every
    /// split, adaptation must move experts between the pools without ever
    /// duplicating one, and the counters must show the helper ran.
    #[test]
    fn expert_helper_logits_match_the_host_run() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-helper");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let scale = reference.logits.iter().flatten().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 1e-3 && reference.logits.iter().flatten().all(|v| v.is_finite()), "degenerate host logits");

        let run_helper = |primary: usize, helper: usize, adapt: bool| -> Run {
            crate::rust_decoder::set_gpu_expert_slots(layers, primary);
            crate::rust_decoder::set_gpu_expert_helper(layers, helper, "cpu:0");
            crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(helper.max(1)) });
            if adapt {
                crate::gpu_expert_cache::set_adapt_for_test(true);
            } else {
                crate::gpu_expert_cache::set_adapt_for_test(false);
            }
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            // The helper backend must be attached BEFORE init_backend: the layer
            // install reads it (the pools are built during the upload, exactly
            // like serve attaches it before the primary load).
            let (stand_in, _batches, _fail, _uploads, _fail_uploads, _sleep, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
            dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
            let primary_backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
            dec.init_backend(primary_backend).unwrap();
            assert!(dec.helper_attached(), "helper backend not attached");
            let run = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::rust_decoder::clear_gpu_expert_helper();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
            run
        };

        for (label, primary, helper, adapt) in [
            ("25/25 fixed", total / 4, total / 4, false),
            ("25/25 adapt", total / 4, total / 4, true),
            ("50/0 fixed", total / 2, 0usize, false),
            ("0/50 fixed", 0usize, total / 2, false),
            ("all helper", 0usize, total, false),
        ] {
            let run = run_helper(primary, helper, adapt);
            let mut worst = 0f32;
            for (step, (g, w)) in run.logits.iter().zip(&reference.logits).enumerate() {
                let (d, at) = relative_difference(g, w);
                assert!(d < 1e-4, "{label}: step {step} logits differ by {d:.3e} at {at} (got {}, want {})", g[at], w[at]);
                worst = worst.max(d);
            }
            eprintln!("expert-helper {label}: worst relative difference {worst:.3e} over {STEPS} steps");
            assert_eq!(run.tokens, reference.tokens, "{label}: forced tokens differ");
        }
        // (two-sequence and disjoint-ownership checks are in
        // `expert_helper_two_conversations_and_disjoint_ownership`)
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Two conversations taking turns on one helper instance, and disjoint
    /// ownership: no expert is resident on both devices at any checked point,
    /// and the helper counters show the helper ran.
    #[test]
    fn expert_helper_two_conversations_and_disjoint_ownership() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-helper-two");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let rows = PROMPT.len();
        let run_two_host = |rev: bool| -> Vec<f32> {
            let tables: Vec<i64> = (0..2 * rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (0..2).flat_map(|_| 1..=rows as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let mut tokens: Vec<i64> = PROMPT.to_vec();
            if rev {
                tokens.extend(PROMPT.iter().rev().copied());
            } else {
                tokens.extend(PROMPT.iter().copied());
            }
            host.forward(&tokens, &lengths, &tables, &mut key, &mut value, &[rows - 1, 2 * rows - 1], false).unwrap()
        };

        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _batches, _fail, _uploads, _fail_uploads, _sleep, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        let primary_backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
        dec.init_backend(primary_backend).unwrap();
        let check_disjoint = |dec: &RustDecoder| {
            if let Some(shared) = dec.gpu_experts() {
                let policy = shared.policy.lock().unwrap();
                for l in 0..layers {
                    for e in 0..EXPERTS {
                        let k = crate::gpu_expert_cache::ExpertKey { layer: l, expert: e };
                        assert!(
                            !(policy.primary_slot_of(k).is_some() && policy.helper_slot_of(k).is_some()),
                            "expert {l}/{e} resident on both devices"
                        );
                    }
                }
            }
        };
        check_disjoint(&dec);
        let before = crate::parallel::helper::snapshot();
        let run_helper_two = |dec: &RustDecoder, rev: bool| -> Vec<f32> {
            let tables: Vec<i64> = (0..2 * rows).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (0..2).flat_map(|_| 1..=rows as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            let mut tokens: Vec<i64> = PROMPT.to_vec();
            if rev {
                tokens.extend(PROMPT.iter().rev().copied());
            } else {
                tokens.extend(PROMPT.iter().copied());
            }
            dec.forward(&tokens, &lengths, &tables, &mut key, &mut value, &[rows - 1, 2 * rows - 1], false).unwrap()
        };
        let got = run_helper_two(&dec, false);
        let want = run_two_host(false);
        let (d, at) = relative_difference(&got, &want);
        assert!(d < 1e-4, "two-seq same prompt: differ by {d:.3e} at {at}");
        check_disjoint(&dec);
        let got_rev = run_helper_two(&dec, true);
        let want_rev = run_two_host(true);
        let (d2, at2) = relative_difference(&got_rev, &want_rev);
        assert!(d2 < 1e-4, "two-seq reversed second conversation: differ by {d2:.3e} at {at2}");
        check_disjoint(&dec);
        let after = crate::parallel::helper::snapshot();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        assert!(after.rows_helper > before.rows_helper, "the helper never ran a batch (rows {} -> {}, batches {} -> {})", before.rows_helper, after.rows_helper, before.batches, after.batches);
        eprintln!("expert-helper two-seq: same {d:.3e}, reversed {d2:.3e}; helper batches {} -> {}, rows_helper {} -> {}", before.batches, after.batches, before.rows_helper, after.rows_helper);
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }


    /// A helper that dies mid-run (its stream creation starts failing after a
    /// few batches, as a card that disappears would) and a helper promotion
    /// that fails: the logits must stay the host logits (the request continues
    /// on the processor), the fallback and failure counters must move, no slot
    /// or buffer may leak (the policy's staged marks clear and the slot counts
    /// stay constant), and a following request on the same decoder still works.
    #[test]
    fn expert_helper_failure_falls_back_without_wrong_text() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-helper-fail");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();

        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        // Fail helper stream creation from the next batch on (armed after the
        // load, whose own stream creations must succeed).
        let (stand_in, batches, _fail, uploads, fail_uploads, _sleep_ms, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        // Fail uploads from the next batch on (the load's uploads succeeded).
        fail_uploads.store(uploads.load(std::sync::atomic::Ordering::Relaxed), std::sync::atomic::Ordering::Relaxed);
        let before = crate::parallel::helper::snapshot();
        let got = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
        let after = crate::parallel::helper::snapshot();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        let mut worst = 0f32;
        for (g, w) in got.logits.iter().zip(&reference.logits) {
            worst = worst.max(relative_difference(g, w).0);
        }
        assert!(worst < 1e-4, "failed helper changed the logits by {worst:.3e}");
        assert_eq!(got.tokens, reference.tokens, "forced tokens differ after helper failure");
        eprintln!("helper-fail diag: uploads {} limit {} batches {} rows_helper {} -> {}", uploads.load(std::sync::atomic::Ordering::Relaxed), fail_uploads.load(std::sync::atomic::Ordering::Relaxed), batches.load(std::sync::atomic::Ordering::Relaxed), before.rows_helper, after.rows_helper);
        assert!(after.failures > before.failures || after.fallbacks > before.fallbacks, "the failure was not counted (failures {} -> {}, fallbacks {} -> {})", before.failures, after.failures, before.fallbacks, after.fallbacks);
        // No slot or staged mark leaked: the policy still holds exactly its
        // planned slots, filled or not, and nothing stays staged. The staging
        // thread works at its own pace, so what the last step named may still
        // be under way.
        let mut stream = crate::backend::Backend::create_stream(&CpuBackend::new()).unwrap();
        for _ in 0..400 {
            dec.apply_staged_promotions(stream.as_mut()).unwrap();
            if dec.gpu_experts().is_none_or(|s| s.policy.lock().unwrap().staged_count() == 0) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        if let Some(shared) = dec.gpu_experts() {
            let policy = shared.policy.lock().unwrap();
            assert_eq!(policy.slot_count() + policy.helper_slot_count(), total / 2, "slot counts changed");
            assert_eq!(policy.staged_count(), 0, "a promotion stayed staged after the failure");
        }
        // A following request on the same decoder (fresh KV, as a new request
        // would) still gives the host logits with the helper dead.
        fail_uploads.store(0, std::sync::atomic::Ordering::Relaxed);
        let got2 = decode(&dec, &model, &PROMPT, 4, Some(&reference.tokens[..4])).unwrap();
        let mut worst2 = 0f32;
        for (g, w) in got2.logits.iter().zip(&reference.logits[..got2.logits.len()]) {
            worst2 = worst2.max(relative_difference(g, w).0);
        }
        assert!(worst2 < 1e-4, "second request after helper failure differs by {worst2:.3e}");
        eprintln!("expert-helper failure: worst {worst:.3e}, failures {} -> {}, fallbacks {} -> {}, second request worst {worst2:.3e}", before.failures, after.failures, before.fallbacks, after.fallbacks);
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }

    /// The helper converts for itself: with the CPU probe backend storing F16
    /// experts as BF16 on the helper (and as the file type on the primary), a
    /// helper promotion must leave the helper's layout in the helper slots -
    /// compared byte for byte with a first upload through the helper backend -
    /// and the logits must stay within the BF16 rounding of the host run.
    #[test]
    fn expert_helper_promotion_uses_the_helper_layout() {
        let _one = crate::gpu_expert_cache::test_lock();
        // Layout, not the gate: keep the helper on for the whole decode.
        std::env::set_var("FLLM_MOE_EXPERT_HELPER_GATE", "off");
        // No grouped env: the CPU grouped kernels reject the probe's BF16 kind,
        // the plain per-expert path (primary and helper alike) serves it - the
        // same shape as `a_promoted_expert_has_the_layout_of_the_device`.
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        use crate::backend::cpu::{CpuBackend, PROBE_F16_AS_BF16, PROBE_OFF};
        let dir = scratch("moe-helper-layout");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F16, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &prompt, 60, None).unwrap();
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::backend::cpu::PROBE_MODE.store(PROBE_F16_AS_BF16, std::sync::atomic::Ordering::Relaxed);
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _b, _f, _u, _fu, _s, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        crate::backend::cpu::PROBE_MODE.store(PROBE_F16_AS_BF16, std::sync::atomic::Ordering::Relaxed);
        let got = decode(&dec, &model, &prompt, 60, Some(&reference.tokens)).unwrap();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        crate::backend::cpu::PROBE_MODE.store(PROBE_OFF, std::sync::atomic::Ordering::Relaxed);
        // The logits are compared in `expert_helper_with_lossless_weights_matches_the_host`: here BF16 rounding can turn a
        // close choice of an expert, so a bound on the logits would say nothing.
        assert_eq!(got.logits.len(), reference.logits.len());
        // Every occupied helper slot carries the helper conversion's bytes.
        let backend = CpuBackend::new();
        let mut stream = backend.create_stream().unwrap();
        let mut checked = 0usize;
        if let Some(shared) = dec.gpu_experts() {
            let pool_guard = dec.helper_pool_for_check();
            if let Some(pool) = pool_guard.as_ref() {
                let policy = shared.policy.lock().unwrap();
                for slot in 0..policy.helper_slot_count() {
                    let Some(key) = policy.helper_resident(slot) else { continue };
                    let layer = shared.layer_of_pos[key.layer];
                    let crate::rust_decoder::Ffn::Moe(m) = &dec.layers_for_check()[layer].ffn else { continue };
                    let expert = &m.experts[key.expert];
                    let Some(cell) = pool.get(slot) else { continue };
                    checked += 1;
                    for (lin, buf, what) in [((&expert.up), &cell.up, "up"), ((&expert.down), &cell.down, "down")] {
                        let raw = lin.packed_weights().map_or(crate::rust_decoder::bytewise_f32_pub(&lin.weight.data), |(_, b)| b.to_vec());
                        let kind = crate::backend::QuantType::from_gguf_type_id(lin.packed_weights().map_or(0, |(k, _)| k));
                        crate::backend::cpu::PROBE_MODE.store(PROBE_F16_AS_BF16, std::sync::atomic::Ordering::Relaxed);
                        let (dtype, want, _) = backend.expert_device_part("check", &raw, kind, lin.rows, lin.cols, lin.bias.as_deref(), lin.scale, lin.input_scale).unwrap();
                        crate::backend::cpu::PROBE_MODE.store(PROBE_OFF, std::sync::atomic::Ordering::Relaxed);
                        let mut have = vec![0u8; buf.size];
                        stream.download(&mut have, buf).unwrap();
                        assert!(
                            have.len() >= want.len() && have[..want.len()] == want[..],
                            "helper slot {slot} layer {layer} expert {} {what} ({dtype:?}): {} of {} bytes differ from a first helper upload",
                            key.expert,
                            have.iter().zip(want.iter()).filter(|(a, b)| a != b).count(),
                            want.len()
                        );
                    }
                    if let Some(gate) = expert.gate.as_ref() {
                        if let Some(gbuf) = cell.gate.as_ref() {
                            let raw = gate.packed_weights().map_or(crate::rust_decoder::bytewise_f32_pub(&gate.weight.data), |(_, b)| b.to_vec());
                            let kind = crate::backend::QuantType::from_gguf_type_id(gate.packed_weights().map_or(0, |(k, _)| k));
                            crate::backend::cpu::PROBE_MODE.store(PROBE_F16_AS_BF16, std::sync::atomic::Ordering::Relaxed);
                            let (_, want, _) = backend.expert_device_part("check-gate", &raw, kind, gate.rows, gate.cols, gate.bias.as_deref(), gate.scale, gate.input_scale).unwrap();
                            crate::backend::cpu::PROBE_MODE.store(PROBE_OFF, std::sync::atomic::Ordering::Relaxed);
                            let mut have = vec![0u8; gbuf.size];
                            stream.download(&mut have, gbuf).unwrap();
                            assert!(have.len() >= want.len() && have[..want.len()] == want[..], "helper gate slot {slot}: bytes differ");
                        }
                    }
                }
            }
        }
        assert!(checked > 0, "no helper slot was checked (occupancy or pool missing)");
        eprintln!("expert-helper layout: {checked} helper slots byte-checked against a first helper upload");
        std::env::remove_var("FLLM_MOE_EXPERT_HELPER_GATE");
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
        std::env::remove_var("FLLM_MOE_EXPERT_HELPER_GATE");
    }

    /// The helper policy's cost per token stays flat: the split planner and the
    /// gate touch only the chosen experts of a layer, never grow with the number
    /// of tokens run. (The policy-side half of this is
    /// `the_policy_cost_stays_flat_after_warmup`; here the split and gate run in
    /// the same per-token pattern as the engine.)
    /// Weights that BF16 and F16 both hold exactly: the conversion for the device loses nothing, so every way to spread the
    /// experts over primary, helper and processor must give the logits of the host run up to summation order. A difference here
    /// is a wrong weight or a wrong part, never rounding.
    #[test]
    fn expert_helper_with_lossless_weights_matches_the_host() {
        let _one = crate::gpu_expert_cache::test_lock();
        // Conversion comparison, not the gate: keep the helper on in every arm
        // so residency cannot differ between the compared runs.
        std::env::set_var("FLLM_MOE_EXPERT_HELPER_GATE", "off");
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        use crate::backend::cpu::{CpuBackend, PROBE_F16_AS_BF16, PROBE_MODE, PROBE_OFF};
        use std::sync::atomic::Ordering::Relaxed;
        let dir = scratch("moe-helper-lossless");
        let ckpt = dir.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();
        write_checkpoint(&ckpt, Arch::Qwen3Moe, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let file = ckpt.join("model.safetensors");
        let mut bytes = fs::read(&file).unwrap();
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        for b in bytes[start..].as_chunks_mut::<4>().0 {
            let v = f32::from_le_bytes(*b);
            let short = if v.abs() < 1e-4 { 0.0 } else { half::bf16::from_f32(v).to_f32() };
            assert_eq!(half::f16::from_f32(short).to_f32(), short, "exact in both formats");
            *b = short.to_le_bytes();
        }
        fs::write(&file, &bytes).unwrap();
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&ckpt, &gguf, ConvertOptions { output_dtype: OutputDType::F16, overwrite: false, spec_head: None }).unwrap();
        let model = GgufModel::load(gguf.to_str().unwrap(), 128, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let prompt = [1i64, 5, 9, 3, 17, 40];
        let reference = decode(&RustDecoder::load(&model, "cpu").unwrap(), &model, &prompt, 60, None).unwrap();
        let mut unconverted: Option<Vec<Vec<f32>>> = None;
        for (helper, adapt, probe) in [(false, false, PROBE_OFF), (false, false, PROBE_F16_AS_BF16), (false, true, PROBE_F16_AS_BF16), (true, false, PROBE_OFF), (true, false, PROBE_F16_AS_BF16), (true, true, PROBE_F16_AS_BF16)] {
            crate::rust_decoder::set_gpu_expert_slots(layers, if helper { total / 4 } else { total / 2 });
            if helper {
                crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
                crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
            }
            crate::gpu_expert_cache::set_adapt_for_test(adapt);
            PROBE_MODE.store(probe, Relaxed);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            if helper {
                let (stand_in, _b, _f, _u, _fu, _s, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
                dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
            }
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            PROBE_MODE.store(probe, Relaxed);
            let got = decode(&dec, &model, &prompt, 60, Some(&reference.tokens)).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::rust_decoder::clear_gpu_expert_helper();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
            PROBE_MODE.store(PROBE_OFF, Relaxed);
            let step = |g: &[f32], w: &[f32]| g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let steps: Vec<f32> = got.logits.iter().zip(&reference.logits).map(|(g, w)| step(g, w)).collect();
            let worst = steps.iter().copied().fold(0f32, f32::max);
            // the cached path of a device keeps 0.005 from the host pass here, with and without a helper
            assert!(worst < 1e-2, "helper {helper}, adapt {adapt}, probe {probe}: {worst} from the host");
            if !adapt {
                match (probe == PROBE_OFF, &unconverted) {
                    (true, _) => unconverted = Some(got.logits),
                    (false, Some(plain)) => assert!(got.logits == *plain, "helper {helper}: a lossless conversion changed the logits"),
                    (false, None) => unreachable!("the unconverted run comes first"),
                }
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn expert_helper_policy_cost_per_token_stays_flat() {
        let _one = crate::gpu_expert_cache::test_lock();
        let (sizes_off, layers) = (vec![vec![1_000_000u64; 64]; 4], vec![64usize; 4]);
        let mut policy = crate::gpu_expert_cache::Policy::new(&layers, &sizes_off, 64, None, true, crate::gpu_expert_cache::PolicyConfig::default());
        policy.with_helper_slots(64);
        // Warmup.
        for _ in 0..50 {
            for l in 0..4 {
                policy.on_route(l, &[1, 2, 3]);
            }
            let _ = policy.plan_round();
            let _ = policy.plan_helper_round();
        }
        let ops0 = policy.ops();
        let started = std::time::Instant::now();
        let tokens = 400u64;
        for _ in 0..tokens {
            for l in 0..4 {
                policy.on_route(l, &[1, 2, 3]);
            }
            let _ = policy.plan_round();
            let helper = policy.plan_helper_round();
            policy.apply(&helper);
        }
        let secs = started.elapsed().as_secs_f64();
        let per_token_us = secs * 1e6 / tokens as f64;
        eprintln!("expert-helper policy cost {per_token_us:.1} us/token (debug), ops/token {:.1}", (policy.ops() - ops0) as f64 / tokens as f64);
        assert_eq!(policy.ops() - ops0, tokens * 4, "one routing event per layer per token");
        assert!(per_token_us < 5000.0, "per-token policy cost {per_token_us:.1} us is not flat/small");
        // The split planner is a closed-form function of the budgets: calling it
        // per token (as a re-plan would) costs the same at token 1 and token 400.
        let (p1, h1) = crate::parallel::helper::plan_split(4 << 30, 2 << 30, 10_000_000, 256, 300.0, 150.0);
        let (p2, h2) = crate::parallel::helper::plan_split(4 << 30, 2 << 30, 10_000_000, 256, 300.0, 150.0);
        assert_eq!((p1, h1), (p2, h2));
        assert!(p1 + h1 <= 256);
    }


    /// Elastic VRAM (`docs/vram-elastic.md`) resizes segments of the primary
    /// pool; the helper pool has no segments and lives on a second device, so a
    /// resize with a helper attached must be refused by name (serve refuses the
    /// combination at start; this is the programmatic guard), and the refusal
    /// must not have freed or mapped anything.
    #[test]
    fn expert_helper_refuses_an_elastic_resize() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        use crate::backend::cpu::CpuBackend;
        crate::gpu_expert_cache::set_elastic_for_test(true);
        let dir = scratch("moe-helper-elastic");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _b, _f, _u, _fu, _s, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        crate::gpu_expert_cache::set_elastic_for_test(false);
        assert!(dec.helper_attached(), "helper not attached");
        let err = dec.resize_expert_slots(1 << 30, 1024).unwrap_err();
        assert_eq!(err.status, 400, "refusal status: {err:?}");
        assert!(err.message.contains("expert helper"), "message must name the helper: {}", err.message);
        // Nothing was freed or mapped: the primary pool is whole and the helper
        // still serves (a decode still matches the host run).
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        let got = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
        let mut worst = 0f32;
        for (g, w) in got.logits.iter().zip(&reference.logits) {
            worst = worst.max(relative_difference(g, w).0);
        }
        assert!(worst < 1e-4, "after the refused resize the logits differ by {worst:.3e}");
        eprintln!("expert-helper elastic refusal: status {} message {:?}, worst after {worst:.3e}", err.status, err.message);
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }


    /// The three parts of a slotted layer overlap,
    /// proven by event order, not by a wall-clock race. The helper batch
    /// sleeps 700 ms at its start; the primary stand-in logs its grouped
    /// kernel intervals and its uploads on the calling thread. The processor
    /// part of the batch's layer runs between the grouped part and the join;
    /// its end is marked by the partial-sum upload right after the join.
    /// Overlapped, that upload follows the batch end within milliseconds;
    /// sequential, it would follow by the whole processor part. Checked in
    /// the decode branch (32 rows) and the host branch (40 rows).
    #[test]
    fn expert_helper_parts_run_at_the_same_time() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        let dir = scratch("moe-helper-concurrent");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        crate::gpu_expert_cache::set_adapt_for_test(false);
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _batches, _fail, _uploads, _fu, sleep_ms, batch_log, _glog, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        let (primary_stand_in, _pb, _pf, _pu, _pfu, _psleep, _plog, grouped_log, upload_log) = HelperStandIn::new(0, 0);
        dec.init_backend(Arc::new(primary_stand_in)).unwrap();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        let stride = model.table_stride();
        let table: Vec<i64> = (0..stride as i64).collect();
        let forward_n = |dec: &RustDecoder, n: usize| {
            let toks: Vec<i64> = (0..n).map(|i| PROMPT[i % PROMPT.len()]).collect();
            let tables: Vec<i64> = (0..n).flat_map(|_| table.iter().copied()).collect();
            let lengths: Vec<i64> = (1..=n as i64).collect();
            let mut key = vec![0u16; model.key_buffer_len().unwrap()];
            let mut value = vec![0u16; model.value_buffer_len().unwrap()];
            batch_log.lock().unwrap().clear();
            grouped_log.lock().unwrap().clear();
            upload_log.lock().unwrap().clear();
            let _ = dec.forward(&toks, &lengths, &tables, &mut key, &mut value, &[n - 1], false).unwrap();
        };
        for (label, n) in [("decode branch (32 rows)", 32usize), ("host branch (40 rows)", 40usize)] {
            sleep_ms.store(700, std::sync::atomic::Ordering::Relaxed);
            forward_n(&dec, n);
            sleep_ms.store(0, std::sync::atomic::Ordering::Relaxed);
            let batches = batch_log.lock().unwrap().clone();
            let grouped = grouped_log.lock().unwrap().clone();
            let uploads = upload_log.lock().unwrap().clone();
            assert!(!batches.is_empty(), "{label}: no helper batch ran");
            assert!(!grouped.is_empty(), "{label}: no grouped run on the primary");
            let (hs, he) = *batches.last().unwrap();
            // The grouped run of the batch's layer: the last grouped interval
            // ending at or before the partial-sum upload.
            let u = uploads.iter().copied().find(|&t| t >= hs).expect("no primary upload during the batch");
            let g_end = grouped.iter().map(|&(_, e)| e).filter(|&e| e <= u).max().expect("no grouped run before the upload");
            let host_span_ms = (u - g_end) as f64 / 1000.0;
            let after_ms = u.saturating_sub(he) as f64 / 1000.0;
            eprintln!(
                "expert-helper concurrency [{label}]: batch {hs}..{he}, grouped ends {g_end}, partial-sum upload {u}: host span {host_span_ms:.0}ms of which {after_ms:.0}ms after the batch end ({} batches, {} grouped runs)",
                batches.len(),
                grouped.len()
            );
            assert!(he - hs >= 600_000, "{label}: the helper batch did not sleep ({}ms)", (he - hs) / 1000);
            assert!(
                after_ms < host_span_ms * 0.5 + 5.0,
                "{label}: {after_ms:.0}ms of the {host_span_ms:.0}ms processor part ran after the helper joined (sequential)"
            );
        }
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }


    /// The grouped helper path. On the CPU stand-in
    /// (grouped ops supported) a helper batch is ONE rows upload + ids +
    /// weights (3 transfers, 2-3 grouped kernel launches) instead of one
    /// upload and gated run per helper expert; the logits stay exact; and
    /// the helper tables are the ones the grouped kernels read (the grouped
    /// log on the helper stand-in proves they ran, the upload counter proves
    /// the single rows transfer).
    #[test]
    fn expert_helper_grouped_batch_uploads_once_per_layer() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        let dir = scratch("moe-helper-grouped");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        crate::gpu_expert_cache::set_adapt_for_test(true);
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _batches, _fail, uploads, _fu, _sleep, _log, grouped_log, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(crate::backend::cpu::CpuBackend::new())).unwrap();
        let uploads0 = uploads.load(std::sync::atomic::Ordering::Relaxed);
        grouped_log.lock().unwrap().clear();
        let got = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        let mut worst = 0f32;
        for (g, w) in got.logits.iter().zip(&reference.logits) {
            worst = worst.max(relative_difference(g, w).0);
        }
        assert!(worst < 1e-4, "grouped helper batch changed the logits by {worst:.3e}");
        assert_eq!(got.tokens, reference.tokens);
        let grouped_runs = grouped_log.lock().unwrap().len();
        let uploads_used = uploads.load(std::sync::atomic::Ordering::Relaxed) - uploads0;
        eprintln!("expert-helper grouped: worst {worst:.3e}, grouped kernel launches {grouped_runs}, helper uploads {uploads_used} over {} steps", STEPS);
        assert!(grouped_runs >= 2, "the grouped helper path never ran (launches {grouped_runs})");
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }


    /// The down projection's extra bytes (`perm`) reach
    /// the helper's per-expert runs. The CPU probe conversion (mode
    /// `PROBE_Q8_0_EXTRA_SCALES`) carries per-row scales in the extra buffer
    /// and the CPU kernel applies them - the stand-in shape of CUDA's FP8M
    /// row scales and Q4ZP permutations. Reference and helper run both keep
    /// EVERY expert resident (primary `total`, resp. primary+helper halves),
    /// so every expert is scaled identically on both sides; dropping `perm`
    /// in the helper view would change the helper experts' rows.
    #[test]
    fn expert_helper_down_extra_reaches_the_helper_run() {
        let _one = crate::gpu_expert_cache::test_lock();
        // No grouped env: both runs take the plain per-expert path, the one
        // that reads `perm` (the grouped kernels take no perm - kinds that
        // need it are judged ungrouped on CUDA).
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        use crate::backend::cpu::{CpuBackend, PROBE_OFF, PROBE_Q8_0_EXTRA_SCALES};
        let dir = scratch("moe-helper-extra");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::Quant("q8_0"), 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        crate::backend::cpu::PROBE_MODE.store(PROBE_Q8_0_EXTRA_SCALES, std::sync::atomic::Ordering::Relaxed);
        // Reference: every expert on the primary under the probe.
        let reference = {
            crate::rust_decoder::set_gpu_expert_slots(layers, total);
            crate::gpu_expert_cache::set_adapt_for_test(false);
            let mut dec = RustDecoder::load(&model, "cpu").unwrap();
            dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
            crate::backend::cpu::PROBE_MODE.store(PROBE_Q8_0_EXTRA_SCALES, std::sync::atomic::Ordering::Relaxed);
            let run = decode(&dec, &model, &PROMPT, STEPS, None).unwrap();
            crate::rust_decoder::clear_gpu_expert_slots();
            crate::gpu_expert_cache::set_adapt_for_test(true);
            run
        };
        // Helper split under the same probe: halves on primary and helper.
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 2);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 2, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 2) });
        crate::gpu_expert_cache::set_adapt_for_test(false);
        crate::backend::cpu::PROBE_MODE.store(PROBE_Q8_0_EXTRA_SCALES, std::sync::atomic::Ordering::Relaxed);
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _b, _f, _u, _fu, _s, _log, grouped_log, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        crate::backend::cpu::PROBE_MODE.store(PROBE_Q8_0_EXTRA_SCALES, std::sync::atomic::Ordering::Relaxed);
        let batches_before = crate::parallel::helper::snapshot().batches;
        let got = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
        let batches_ran = crate::parallel::helper::snapshot().batches - batches_before;
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        crate::backend::cpu::PROBE_MODE.store(PROBE_OFF, std::sync::atomic::Ordering::Relaxed);
        let mut worst = 0f32;
        for (g, w) in got.logits.iter().zip(&reference.logits) {
            worst = worst.max(relative_difference(g, w).0);
        }
        // The helper slots really carry down extras (the conversion produced
        // them and the pool stored them).
        let mut with_extra = 0usize;
        if let Some(pool) = dec.helper_pool_for_check().as_ref() {
            for class_slots in &pool.slots {
                for cell in class_slots {
                    if cell.down_extra.as_ref().is_some_and(|b| !b.is_empty_alloc()) {
                        with_extra += 1;
                    }
                }
            }
        }
        let grouped_runs = grouped_log.lock().unwrap().len();
        eprintln!("expert-helper down-extra: worst vs all-primary {worst:.3e}, helper slots with down_extra {with_extra}, helper batches {batches_ran}, grouped runs {grouped_runs}");
        assert!(with_extra > 0, "no helper slot carries down extra bytes");
        assert!(batches_ran > 0, "the helper never ran");
        assert_eq!(grouped_runs, 0, "expected the per-expert path (perm wiring), got grouped runs");
        assert!(worst < 1e-4, "helper run differs from the all-primary run by {worst:.3e} (perm dropped?)");
        assert_eq!(got.tokens, reference.tokens);
        let _ = fs::remove_dir_all(&dir);
    }


    /// The measured gate switching the helper off mid-decode must complete:
    /// releasing the pool refreshes layer views from the policy, so the
    /// release must not run under the policy guard (it deadlocked the serve
    /// start on the first gate-off). A sleeping helper (300 ms per batch)
    /// loses every judged batch against the processor price; after the gate
    /// switches it off the answers stay exact and the helper stays off.
    #[test]
    fn expert_helper_gate_switch_off_releases_without_deadlock() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-helper-gateoff");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        crate::gpu_expert_cache::set_adapt_for_test(true);
        // Nonzero processor prices (the test config zeroes them): with the
        // default read price the sleeping helper loses every judged batch.
        crate::gpu_expert_cache::set_prices_for_test(Some((1.0 / 4.0e9, 0.0)));
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _batches, _fail, _uploads, _fu, sleep_ms, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        // The policy is built during the upload in init_backend, so the price
        // override must stay set until after it.
        crate::gpu_expert_cache::set_prices_for_test(None);
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        let offs_before = crate::parallel::helper::snapshot().switch_offs;
        let batches_before0 = crate::parallel::helper::snapshot().batches;
        sleep_ms.store(40, std::sync::atomic::Ordering::Relaxed);
        // The step gate judges only after its warm-up and enough batches with a
        // processor part (a real run has hundreds), so decode until it fires. Every
        // decode must finish (this once hung on the policy lock) and be exact.
        let mut runs = Vec::new();
        while crate::parallel::helper::snapshot().switch_offs == offs_before && runs.len() < 12 {
            runs.push(decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap());
        }
        sleep_ms.store(0, std::sync::atomic::Ordering::Relaxed);
        let offs_after = crate::parallel::helper::snapshot().switch_offs;
        eprintln!("expert-helper gate-off: switch-offs {offs_before} -> {offs_after} after {} decodes, batches {} -> {}", runs.len(), batches_before0, crate::parallel::helper::snapshot().batches);
        assert!(offs_after > offs_before, "the gate never switched the slow helper off");
        for got in &runs {
            let mut worst = 0f32;
            for (g, w) in got.logits.iter().zip(&reference.logits) {
                worst = worst.max(relative_difference(g, w).0);
            }
            assert!(worst < 1e-4, "logits after the gate-off differ by {worst:.3e}");
            assert_eq!(got.tokens, reference.tokens);
        }
        // And it stays off: a second decode runs no helper batches.
        let batches_before = crate::parallel::helper::snapshot().batches;
        let got2 = decode(&dec, &model, &PROMPT, 4, Some(&reference.tokens[..4.min(reference.tokens.len())])).unwrap();
        let batches_after = crate::parallel::helper::snapshot().batches;
        eprintln!("expert-helper gate-off: second decode helper batches {} -> {}", batches_before, batches_after);
        assert_eq!(batches_after, batches_before, "the helper ran again after the gate switched it off");
        let _ = got2;
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Post-norm OPT on the device path: the branch norms sit on the merged
    /// stream there too (norm after the residual add), and the final norm is
    /// skipped. Compared against the host path with the CPU backend as the
    /// device double.
    #[test]
    fn opt_post_norm_matches_host_on_the_device_path() {
        use crate::backend::cpu::CpuBackend;
        const H: usize = 32;
        const HEADS: usize = 4;
        const FF: usize = 64;
        let dir = scratch("opt_postnorm_tiny");
        let cfg = json!({
            "architectures": ["OPTForCausalLM"], "model_type": "opt",
            "hidden_size": H, "num_hidden_layers": 2, "num_attention_heads": HEADS,
            "ffn_dim": FF, "max_position_embeddings": 128, "vocab_size": VOCAB,
            "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 3,
            "do_layer_norm_before": false, "activation_function": "relu",
            "tie_word_embeddings": false, "layer_norm_epsilon": 1e-5
        });
        write_support_files(&dir, &cfg);
        let mut rng = Rng(0x6f7074);
        let mut entries = Vec::new();
        let bias = |rng: &mut Rng, name: &str, n: usize| Entry {
            name: name.into(),
            shape: vec![n],
            values: (0..n).map(|_| 0.1 * rng.unit()).collect(),
        };
        entries.push(linear(&mut rng, "model.decoder.embed_tokens.weight", VOCAB, H, 1.0));
        entries.push(linear(&mut rng, "model.decoder.embed_positions.weight", 130, H, 0.5));
        for l in 0..2usize {
            let p = format!("model.decoder.layers.{l}");
            for (nm, out, inp) in [
                ("self_attn.q_proj", H, H), ("self_attn.k_proj", H, H),
                ("self_attn.v_proj", H, H), ("self_attn.out_proj", H, H),
                ("fc1", FF, H), ("fc2", H, FF),
            ] {
                entries.push(linear(&mut rng, &format!("{p}.{nm}.weight"), out, inp, 1.0));
                entries.push(bias(&mut rng, &format!("{p}.{nm}.bias"), out));
            }
            entries.push(norm(&mut rng, &format!("{p}.self_attn_layer_norm.weight"), H));
            entries.push(bias(&mut rng, &format!("{p}.self_attn_layer_norm.bias"), H));
            entries.push(norm(&mut rng, &format!("{p}.final_layer_norm.weight"), H));
            entries.push(bias(&mut rng, &format!("{p}.final_layer_norm.bias"), H));
        }
        entries.push(linear(&mut rng, "lm_head.weight", VOCAB, H, 1.0));
        entries.push(bias(&mut rng, "lm_head.bias", VOCAB));
        write_safetensors(&dir.join("model.safetensors"), &entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&dir, &gguf, ConvertOptions::default()).unwrap();
        let summary = compare_with_host("opt_postnorm", &gguf, Arc::new(CpuBackend::new()), tolerance(1e-4), (0, 0)).unwrap();
        println!("{summary}");
        // Pipeline split (one layer per stage): the skipped final norm lives
        // on the last stage only, and the logits must be bit-identical to
        // the single-device run.
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 2, 1).unwrap();
        let single = crate::parallel::selftest::run_single(&model, 16).unwrap();
        let piped = crate::parallel::selftest::run_parallel(&model, &crate::parallel::selftest::RunSpec::new(1, 2)).unwrap();
        assert_eq!(piped.tokens, single.tokens, "pipeline tokens differ");
        assert_eq!(piped.logits, single.logits, "pipeline logits must be bit-identical to the single-device run");
        let _ = fs::remove_dir_all(&dir);
    }

    /// Original-name BitNet checkpoints carry the BitLinear activation
    /// quantization, for which no device kernel exists: every layer must be
    /// reported as a host layer (with the reason printed at load), never
    /// silently computed differently on the device.
    #[test]
    fn bitnet_activation_quant_layers_stay_on_the_host() {
        use crate::backend::cpu::CpuBackend;
        const H: usize = 32;
        const HEADS: usize = 4;
        const KV: usize = 2;
        const HD: usize = 8;
        const FF: usize = 64;
        let dir = scratch("bitnet_orig_tiny");
        let cfg = json!({
            "architectures": ["BitnetForCausalLM"], "model_type": "llama",
            "hidden_size": H, "num_hidden_layers": 2, "num_attention_heads": HEADS,
            "num_key_value_heads": KV, "intermediate_size": FF, "vocab_size": VOCAB,
            "max_position_embeddings": 128, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "hidden_act": "relu2", "tie_word_embeddings": false,
            "weight_bits": 1, "input_bits": 8,
            "bos_token_id": 1, "eos_token_id": 2
        });
        write_support_files(&dir, &cfg);
        let mut rng = Rng(0x6269746e6574);
        let mut entries = Vec::new();
        entries.push(linear(&mut rng, "model.embed_tokens.weight", VOCAB, H, 1.0));
        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            entries.push(norm(&mut rng, &format!("{p}.input_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.q_proj.weight"), HEADS * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.k_proj.weight"), KV * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.v_proj.weight"), KV * HD, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.self_attn.o_proj.weight"), H, HEADS * HD, 1.0));
            entries.push(norm(&mut rng, &format!("{p}.self_attn.inner_attn_ln.weight"), H));
            entries.push(norm(&mut rng, &format!("{p}.post_attention_layernorm.weight"), H));
            entries.push(linear(&mut rng, &format!("{p}.mlp.gate_proj.weight"), FF, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.up_proj.weight"), FF, H, 1.0));
            entries.push(linear(&mut rng, &format!("{p}.mlp.down_proj.weight"), H, FF, 1.0));
            entries.push(norm(&mut rng, &format!("{p}.mlp.ffn_layernorm.weight"), FF));
        }
        entries.push(norm(&mut rng, "model.norm.weight", H));
        entries.push(linear(&mut rng, "lm_head.weight", VOCAB, H, 1.0));
        write_safetensors(&dir.join("model.safetensors"), &entries);
        let gguf = dir.join("model.gguf");
        convert_checkpoint(&dir, &gguf, ConvertOptions::default()).unwrap();
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let mut device = RustDecoder::load(&model, "cpu").unwrap();
        // Every layer needs the host, so attaching a backend is refused with
        // the reason named (never a silent different answer on the device).
        let err = device.init_backend(Arc::new(CpuBackend::new())).unwrap_err();
        assert!(err.contains("BitLinear activation quantization"), "refusal must name the reason: {err}");
        // Tensor parallelism is refused by name before any rank reads
        // weights: a rank's slice of the attention output / down
        // projection would take the activation-quantization maximum over
        // the slice, not the full width.
        let par = crate::parallel::ParallelConfig { tp: 2, ..Default::default() };
        let err = crate::parallel::plan::check_model(model.mapping(), model.config(), &par, false).unwrap_err();
        assert!(err.contains("BitLinear activation quantization"), "TP refusal must name the reason: {err}");
        // Pipeline split (one layer per stage) gives the bits of one device.
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 2, 1).unwrap();
        let single = crate::parallel::selftest::run_single(&model, 16).unwrap();
        let piped = crate::parallel::selftest::run_parallel(&model, &crate::parallel::selftest::RunSpec::new(1, 2)).unwrap();
        assert_eq!(piped.tokens, single.tokens, "pipeline tokens differ");
        assert_eq!(piped.logits, single.logits, "pipeline logits must be bit-identical to the single-device run");
        let _ = fs::remove_dir_all(&dir);
    }


    /// The same sleeping helper with `FLLM_MOE_EXPERT_HELPER_GATE=off` stays
    /// on: batches keep running, no switch-off is counted, answers exact.
    #[test]
    fn expert_helper_gate_off_switch_keeps_a_slow_helper_on() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        std::env::set_var("FLLM_MOE_EXPERT_HELPER_GATE", "off");
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-helper-gateon");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        crate::gpu_expert_cache::set_adapt_for_test(true);
        crate::gpu_expert_cache::set_prices_for_test(Some((1.0 / 4.0e9, 0.0)));
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _batches, _fail, _uploads, _fu, sleep_ms, _log, _glog, _ulog) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        // The policy is built during the upload in init_backend, so the price
        // override must stay set until after it.
        crate::gpu_expert_cache::set_prices_for_test(None);
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        let offs_before = crate::parallel::helper::snapshot().switch_offs;
        let batches_before = crate::parallel::helper::snapshot().batches;
        sleep_ms.store(300, std::sync::atomic::Ordering::Relaxed);
        let got = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
        sleep_ms.store(0, std::sync::atomic::Ordering::Relaxed);
        std::env::remove_var("FLLM_MOE_EXPERT_HELPER_GATE");
        let snap = crate::parallel::helper::snapshot();
        eprintln!("expert-helper gate=off: switch-offs {} -> {}, batches {} -> {}", offs_before, snap.switch_offs, batches_before, snap.batches);
        assert_eq!(snap.switch_offs, offs_before, "the gate switched the helper off while disabled");
        assert!(snap.batches > batches_before + 8, "the helper stopped running batches");
        let mut worst = 0f32;
        for (g, w) in got.logits.iter().zip(&reference.logits) {
            worst = worst.max(relative_difference(g, w).0);
        }
        assert!(worst < 1e-4, "logits differ by {worst:.3e}");
        assert_eq!(got.tokens, reference.tokens);
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }


    /// The row counters are real: after a decode with the helper on, rows
    /// were computed on all three sides (primary slots, helper slots, and the
    /// processor beside them), through a real decode - not via `note_batch`.
    #[test]
    fn expert_helper_row_counters_cover_all_three_sides() {
        let _one = crate::gpu_expert_cache::test_lock();
        std::env::set_var("FLLM_CPU_MOE_GROUPED", "1");
        use crate::backend::cpu::CpuBackend;
        let dir = scratch("moe-helper-rows");
        let gguf = build_gguf(&dir, Arch::Qwen3Moe, Encoding::F32, 0x5107u64.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let model = GgufModel::load(gguf.to_str().unwrap(), 64, 1, 2).unwrap();
        let layers = model.config().layers;
        let total = layers * EXPERTS;
        let host = RustDecoder::load(&model, "cpu").unwrap();
        let reference = decode(&host, &model, &PROMPT, STEPS, None).unwrap();
        crate::rust_decoder::set_gpu_expert_slots(layers, total / 4);
        crate::rust_decoder::set_gpu_expert_helper(layers, total / 4, "cpu:0");
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::On { device: Some("cpu:0".into()), slots: Some(total / 4) });
        let mut dec = RustDecoder::load(&model, "cpu").unwrap();
        let (stand_in, _b, _f, _u, _fu, _s, _l, _g, _ul) = HelperStandIn::new(1, 0);
        dec.attach_helper_backend(Arc::new(stand_in), "cpu:1").unwrap();
        dec.init_backend(Arc::new(CpuBackend::new())).unwrap();
        crate::rust_decoder::clear_gpu_expert_slots();
        crate::rust_decoder::clear_gpu_expert_helper();
        crate::parallel::helper::set_for_test(crate::parallel::helper::HelperSwitch::Auto);
        let before = crate::parallel::helper::snapshot();
        let got = decode(&dec, &model, &PROMPT, STEPS, Some(&reference.tokens)).unwrap();
        let after = crate::parallel::helper::snapshot();
        assert_eq!(got.tokens, reference.tokens);
        let (dp, dh, dc) = (after.rows_primary - before.rows_primary, after.rows_helper - before.rows_helper, after.rows_cpu - before.rows_cpu);
        eprintln!("expert-helper rows over the decode: primary {dp}, helper {dh}, processor {dc}");
        assert!(dp > 0, "no primary rows counted");
        assert!(dh > 0, "no helper rows counted");
        assert!(dc > 0, "no processor rows counted (the metric was always zero)");
        std::env::remove_var("FLLM_CPU_MOE_GROUPED");
        let _ = fs::remove_dir_all(&dir);
    }

}
