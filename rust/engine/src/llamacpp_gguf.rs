//! Files written by llama.cpp whose tensors are laid out or named in another way than fLLM's own converter does it. The view
//! shares every payload: a fused matrix is read as the row ranges it was stacked from.
use fllm_gguf_probe::MappedGguf;
use serde_json::Value;
use std::sync::Arc;

fn dims<'a>(mapping: &'a MappedGguf, name: &str) -> Option<&'a [u64]> {
    mapping.index().tensors.iter().find(|t| t.name == name).map(|t| t.dimensions.as_slice())
}

fn number(mapping: &MappedGguf, key: &str) -> Option<usize> {
    mapping.index().metadata.get(key)?.as_u64()?.try_into().ok()
}

/// Newer Qwen3.5 / Qwen3-Next files fuse the projections of a linear attention layer: `attn_qkv_gate` is `attn_qkv` over
/// `attn_gate`, `ssm_beta_alpha` is `ssm_beta` over `ssm_alpha`.
fn split_delta_net(mapping: MappedGguf, arch: &str) -> Result<MappedGguf, String> {
    let mut slices: Vec<(String, String, usize, usize)> = Vec::new();
    for tensor in &mapping.index().tensors {
        let (prefix, parts) = if let Some(prefix) = tensor.name.strip_suffix(".attn_qkv_gate.weight") {
            (prefix, ["attn_qkv", "attn_gate"])
        } else if let Some(prefix) = tensor.name.strip_suffix(".ssm_beta_alpha.weight") {
            (prefix, ["ssm_beta", "ssm_alpha"])
        } else {
            continue;
        };
        if dims(&mapping, &format!("{prefix}.{}.weight", parts[0])).is_some() {
            continue; // the view of Qwen4 / Qwen3.8 has read it as its parts already
        }
        let rows = *tensor.dimensions.get(1).ok_or_else(|| format!("{} is not a matrix", tensor.name))? as usize;
        let second = if parts[0] == "attn_qkv" {
            number(&mapping, &format!("{arch}.ssm.inner_size")).ok_or_else(|| format!("missing {arch}.ssm.inner_size"))?
        } else {
            rows / 2
        };
        let first = rows.checked_sub(second).filter(|r| *r > 0).ok_or_else(|| format!("{} has too few rows", tensor.name))?;
        slices.push((format!("{prefix}.{}.weight", parts[0]), tensor.name.clone(), 0, first));
        slices.push((format!("{prefix}.{}.weight", parts[1]), tensor.name.clone(), first, second));
    }
    if slices.is_empty() {
        return Ok(mapping);
    }
    mapping.with_row_slices(&slices)
}

/// LFM2: `shortconv.l_cache`, layers without KV heads are the convolutions, and the final norm is called `token_embd_norm`.
fn lfm2(mapping: MappedGguf, arch: &str) -> Result<MappedGguf, String> {
    let Some(kernel) = number(&mapping, &format!("{arch}.shortconv.l_cache")) else { return Ok(mapping) };
    let kv_key = format!("{arch}.attention.head_count_kv");
    let layers = number(&mapping, &format!("{arch}.block_count")).ok_or("missing LFM2 block_count")?;
    let kv: Vec<u64> = match mapping.index().metadata.get(&kv_key) {
        Some(Value::Array(list)) => list.iter().map(|v| v.as_u64().unwrap_or(0)).collect(),
        Some(v) => vec![v.as_u64().unwrap_or(0); layers],
        None => return Err(format!("missing {kv_key}")),
    };
    // The scalar KV-head count describes layer 0 for this program's `ModelConfig`; per-layer geometry
    // comes from `attention.head_count_kv` as an array (see `config.rs::parse_geometry`), so the
    // per-layer values are kept. Layers with 0 KV heads are the ShortConv layers.
    let _ = kv.iter().copied().max().filter(|h| *h > 0).ok_or("LFM2 without attention layers")?;
    let mut renames = Vec::new();
    for tensor in &mapping.index().tensors {
        for (from, to) in [(".shortconv.in_proj.", ".shortconv_in."), (".shortconv.out_proj.", ".shortconv_out."), (".shortconv.conv.", ".shortconv_conv.")] {
            if tensor.name.contains(from) {
                renames.push((tensor.name.clone(), tensor.name.replace(from, to)));
            }
        }
    }
    if dims(&mapping, "output_norm.weight").is_none() && dims(&mapping, "token_embd_norm.weight").is_some() {
        renames.push(("token_embd_norm.weight".into(), "output_norm.weight".into()));
    }
    let viewed = mapping
        .with_renamed_tensors(&renames)?
        .with_metadata_default(&format!("{arch}.shortconv.kernel"), Value::from(kernel))
        .with_metadata_default(&format!("{arch}.shortconv.layer_flags"), kv.iter().map(|h| Value::Bool(*h == 0)).collect());
    Ok(viewed)
}

/// The engine view of a borrowed mapping (same renames as `view`, for callers holding an `Arc`).
pub(crate) fn view_ref(mapping: &Arc<MappedGguf>) -> Result<MappedGguf, String> {
    let arch = mapping.index().metadata.get("general.architecture").and_then(Value::as_str).unwrap_or_default().to_owned();
    let owned = mapping.with_tensor_aliases(&[]).unwrap_or_else(|_| mapping.with_metadata("__view_probe__", Value::Null));
    match arch.as_str() {
        "lfm2" | "lfm2moe" => lfm2(owned, &arch),
        // A view failure must surface with its message, not fall back to the unviewed mapping.
        "zaya1" => zaya1(owned),
        _ => Ok(owned),
    }
}

/// llama.cpp ZAYA (`zaya1`): the same weights as this program's `zaya` layout under other names and with the
/// four residual vectors folded. Per layer the residual is `(branch + hb) * hs + (x + rb) * rs`, which the
/// llama.cpp graph computes as `branch * hs + x * rs + (hb * hs + rb * rs)`, so it stores the two scales and
/// one bias. The value projection is one `attn_v` tensor whose first half is the current token and whose
/// second half is the delayed one. The grouped convolution is stored permuted to
/// `[head_dim, head_dim, groups, taps]`; this program reads `[taps, head_dim, channels]`.
/// The router's final projection bias (absent in released files) is renamed along when present.
fn zaya1(mapping: MappedGguf) -> Result<MappedGguf, String> {
    let layers = number(&mapping, "zaya1.block_count").ok_or("missing zaya1.block_count")?;
    let kv_heads = number(&mapping, "zaya1.attention.head_count_kv").ok_or("missing zaya1.attention.head_count_kv")?;
    let head_dim = number(&mapping, "zaya1.attention.key_length").ok_or("missing zaya1.attention.key_length")?;
    let experts = number(&mapping, "zaya1.expert_count").ok_or("missing zaya1.expert_count")?;
    let router = number(&mapping, "zaya1.router_hidden_size").ok_or("missing zaya1.router_hidden_size")?;
    let kernel = number(&mapping, "zaya1.ssm.conv_kernel").ok_or("missing zaya1.ssm.conv_kernel")?;
    let mut renames: Vec<(String, String)> = vec![
        ("res_scale_in.weight".into(), "zaya_input_scale.weight".into()),
        ("res_scale_in.bias".into(), "zaya_input_bias.weight".into()),
    ];
    // the value halves are row ranges of the fused projection (rows are output channels)
    let half = kv_heads * head_dim / 2;
    let mut slices: Vec<(String, String, usize, usize)> = Vec::new();
    for i in 0..layers {
        for (from, to) in [
            (format!("blk.{i}.ssm_conv1d.weight"), format!("blk.{i}.zaya_conv_dw.weight")),
            (format!("blk.{i}.ssm_conv1d.bias"), format!("blk.{i}.zaya_conv_dw.bias")),
            (format!("blk.{i}.cca_conv_grp.weight"), format!("blk.{i}.zaya_conv_g.weight")),
            (format!("blk.{i}.cca_conv_grp.bias"), format!("blk.{i}.zaya_conv_g.bias")),
            (format!("blk.{i}.cca_temp.weight"), format!("blk.{i}.zaya_temp.weight")),
            (format!("blk.{i}.attn_res_scale_hs.weight"), format!("blk.{i}.zaya_res_attn_hs.weight")),
            (format!("blk.{i}.attn_resid_scale.weight"), format!("blk.{i}.zaya_res_attn_rs.weight")),
            (format!("blk.{i}.attn_resid_scale.bias"), format!("blk.{i}.zaya_res_attn_rb.weight")),
            (format!("blk.{i}.ffn_res_scale_hs.weight"), format!("blk.{i}.zaya_res_mlp_hs.weight")),
            (format!("blk.{i}.ffn_resid_scale.weight"), format!("blk.{i}.zaya_res_mlp_rs.weight")),
            (format!("blk.{i}.ffn_resid_scale.bias"), format!("blk.{i}.zaya_res_mlp_rb.weight")),
            (format!("blk.{i}.ffn_gate_inp.weight"), format!("blk.{i}.zaya_router_down.weight")),
            (format!("blk.{i}.ffn_gate_inp.bias"), format!("blk.{i}.zaya_router_down.bias")),
            (format!("blk.{i}.ffn_router_norm.weight"), format!("blk.{i}.zaya_router_norm.weight")),
            (format!("blk.{i}.ffn_router_fc1.weight"), format!("blk.{i}.zaya_router_fc1.weight")),
            (format!("blk.{i}.ffn_router_fc1.bias"), format!("blk.{i}.zaya_router_fc1.bias")),
            (format!("blk.{i}.ffn_router_fc2.weight"), format!("blk.{i}.zaya_router_fc2.weight")),
            (format!("blk.{i}.ffn_router_fc2.bias"), format!("blk.{i}.zaya_router_fc2.bias")),
        ] {
            if dims(&mapping, &from).is_some() {
                renames.push((from, to));
            }
        }
        if i > 0 {
            renames.push((format!("blk.{i}.ffn_router_eda.weight"), format!("blk.{i}.zaya_router_scale.weight")));
        }
        slices.push((format!("blk.{i}.zaya_v_cur.weight"), format!("blk.{i}.attn_v.weight"), 0, half));
        slices.push((format!("blk.{i}.zaya_v_del.weight"), format!("blk.{i}.attn_v.weight"), half, half));
    }
    // The router's final projection: weight (and bias, when a file carries one) becomes the
    // `ffn_gate_inp` the loader reads; the reference projection has bias=False, so real files
    // carry none, but a bias that is present must be computed, not dropped.
    let mut router_out: Vec<(String, String)> = Vec::new();
    for i in 0..layers {
        if dims(&mapping, &format!("blk.{i}.ffn_router_out.weight")).is_some() {
            router_out.push((format!("blk.{i}.ffn_router_out.weight"), format!("blk.{i}.ffn_gate_inp.weight")));
        }
        if dims(&mapping, &format!("blk.{i}.ffn_router_out.bias")).is_some() {
            router_out.push((format!("blk.{i}.ffn_router_out.bias"), format!("blk.{i}.ffn_gate_inp.bias")));
        }
    }
    let viewed = mapping
        .with_renamed_tensors(&renames)?
        .with_renamed_tensors(&router_out)?
        .with_row_slices(&slices)?
        .with_architecture_alias("zaya1", "zaya");
    // The folded residual bias is unpacked by the decoder loader (see `rust_decoder.rs`); here the
    // alias only completes the metadata the ZAYA parser needs.
    let _ = (head_dim, experts);
    Ok(viewed
        .with_metadata_default("zaya.attention.cca_kernels", Value::from([kernel, kernel]))
        .with_metadata_default("zaya.router.hidden_size", Value::from(router))
        .with_metadata("zaya.expert_count", Value::from(experts + 1))
        .with_metadata_default("zaya.expert_zero_count", Value::from(1))
        .with_metadata_default("zaya.expert_weights_norm", Value::Bool(false)))
}

/// The engine view of `mapping`, whose architecture is already the canonical one.
pub(crate) fn view(mapping: MappedGguf) -> Result<MappedGguf, String> {
    let arch = mapping.index().metadata.get("general.architecture").and_then(Value::as_str).unwrap_or_default().to_owned();
    match arch.as_str() {
        "qwen35" | "qwen35moe" | "qwen3next" => split_delta_net(mapping, &arch),
        "lfm2" | "lfm2moe" => lfm2(mapping, &arch),
        "zaya1" => zaya1(mapping),
        _ => Ok(mapping),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fllm_checkpoint::gguf::{write_to, Meta, OutTensor};
    use fllm_checkpoint::safetensors::Payload;
    use std::sync::Arc;

    /// A matrix whose element at `row`, `col` is `100 * row + col`.
    fn tensor(name: &str, cols: usize, rows: usize) -> OutTensor {
        let bytes: Vec<u8> = (0..rows).flat_map(|r| (0..cols).map(move |c| (100 * r + c) as f32)).flat_map(f32::to_le_bytes).collect();
        OutTensor {
            name: name.into(),
            dims: vec![cols as u64, rows as u64],
            source_dtype: "F32".into(),
            dtype: "F32".into(),
            data: Payload::Owned(Arc::new(Vec::new()), 0..0),
            packed: None,
            data_len: bytes.len() as u64,
            source_for_output: None,
            add: 0.0,
            owned: Some(bytes),
            parts: Vec::new(),
        }
    }

    fn open(name: &str, meta: &[(&str, Meta)], tensors: &[OutTensor]) -> MappedGguf {
        let path = std::env::temp_dir().join(format!("fllm-llamacpp-view-{name}-{}.gguf", std::process::id()));
        let meta: Vec<(String, Meta)> = meta.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
        write_to(&mut std::fs::File::create(&path).unwrap(), &meta, tensors).unwrap();
        MappedGguf::open(&path).unwrap()
    }

    fn first_value(mapping: &MappedGguf, name: &str) -> f32 {
        f32::from_le_bytes(mapping.tensor_bytes(name).unwrap()[..4].try_into().unwrap())
    }

    #[test]
    fn fused_delta_net_projections_are_read_as_their_parts() {
        let meta = [("general.architecture", Meta::Str("qwen35".into())), ("qwen35.ssm.inner_size", Meta::U32(4))];
        let file = open("delta", &meta, &[tensor("blk.0.attn_qkv_gate.weight", 8, 14), tensor("blk.0.ssm_beta_alpha.weight", 8, 6)]);
        let view = view(file).unwrap();
        assert_eq!(dims(&view, "blk.0.attn_qkv.weight"), Some(&[8, 10][..]));
        assert_eq!(dims(&view, "blk.0.attn_gate.weight"), Some(&[8, 4][..]));
        assert_eq!(first_value(&view, "blk.0.attn_gate.weight"), 1000.0);
        assert_eq!(first_value(&view, "blk.0.ssm_beta.weight"), 0.0);
        assert_eq!(first_value(&view, "blk.0.ssm_alpha.weight"), 300.0, "beta comes first");
    }

    #[test]
    fn projections_that_another_view_has_split_are_left_alone() {
        let meta = [("general.architecture", Meta::Str("qwen35moe".into())), ("qwen35moe.ssm.inner_size", Meta::U32(4))];
        let file = open("split", &meta, &[tensor("blk.0.attn_qkv_gate.weight", 8, 14), tensor("blk.0.ssm_beta_alpha.weight", 8, 6)]);
        let once = view(file).unwrap();
        let twice = view(once).unwrap();
        assert_eq!(dims(&twice, "blk.0.attn_gate.weight"), Some(&[8, 4][..]));
        assert_eq!(first_value(&twice, "blk.0.ssm_alpha.weight"), 300.0);
    }

    #[test]
    fn lfm2_files_get_the_names_and_layer_kinds_of_this_program() {
        let meta = [
            ("general.architecture", Meta::Str("lfm2".into())),
            ("lfm2.block_count", Meta::U32(2)),
            ("lfm2.shortconv.l_cache", Meta::U32(3)),
            ("lfm2.attention.head_count_kv", Meta::U32s(vec![0, 2])),
        ];
        let file = open("lfm2", &meta, &[tensor("token_embd_norm.weight", 8, 1), tensor("blk.0.shortconv.conv.weight", 3, 8)]);
        let view = view(file).unwrap();
        assert!(dims(&view, "output_norm.weight").is_some() && dims(&view, "token_embd_norm.weight").is_none());
        assert_eq!(dims(&view, "blk.0.shortconv_conv.weight"), Some(&[3, 8][..]));
        let metadata = &view.index().metadata;
        assert_eq!(metadata["lfm2.shortconv.layer_flags"], serde_json::json!([true, false]));
        assert_eq!(metadata["lfm2.attention.head_count_kv"], serde_json::json!([0, 2]), "per-layer KV heads are kept for the geometry parser");
        assert_eq!(metadata["lfm2.shortconv.kernel"], 3);
    }
}
