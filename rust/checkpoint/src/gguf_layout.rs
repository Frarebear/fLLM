//! Layout differences between GGUF files of llama.cpp and files written by this crate's converter, for the architectures where
//! the two disagree although the architecture name is the same.
//!
//! The rotary embedding turns pairs of head values. Hugging Face models pair `(i, i + dims/2)`. llama.cpp reorders the Q/K rows
//! of its Llama-like models so that the pairs are adjacent, `(2i, 2i + 1)`; this converter does the same for fewer models. A file
//! read with the wrong pairs gives fluent-looking nonsense, not an error, so the choice depends on who wrote the file.
use serde_json::{Map, Value};

/// Whether the file has the marks every llama.cpp tool leaves in the header. The converter of this crate writes neither key.
pub fn written_by_llama_cpp(meta: &Map<String, Value>) -> bool {
    meta.contains_key("general.file_type") || meta.contains_key("general.quantization_version")
}

/// Architectures whose Q/K rows llama.cpp stores with adjacent rotary pairs while this converter keeps the Hugging Face order.
const ADJACENT_ONLY_IN_LLAMA_CPP: &[&str] = &["arcee", "baichuan", "ergo", "granitehybrid", "granitemoe", "olmo", "smollm3"];

/// Architectures whose Q/K rows this converter reorders to adjacent pairs while llama.cpp keeps the Hugging Face order.
const ADJACENT_ONLY_HERE: &[&str] = &["bitnet", "exaone"];

/// Whether the two writers use different rotary pairs for `arch`.
pub(crate) fn writers_differ(arch: &str) -> bool {
    ADJACENT_ONLY_IN_LLAMA_CPP.contains(&arch) || ADJACENT_ONLY_HERE.contains(&arch)
}

/// `true`: the rotary pairs are `(i, i + dims/2)`; `false`: they are `(2i, 2i + 1)`. The key `<arch>.rope.neox` decides when the
/// file has it, otherwise the writer of the file and the architecture.
pub fn split_rotary_pairs(meta: &Map<String, Value>, arch: &str) -> bool {
    if let Some(explicit) = meta.get(&format!("{arch}.rope.neox")).or_else(|| meta.get("rope.neox")).and_then(Value::as_bool) {
        return explicit;
    }
    if arch == "bailingmoe3" {
        // llama.cpp reads text files with adjacent pairs (NORM) and VL files with section lanes
        // (MROPE, split pairs); both writers store the checkpoint rows unchanged, so the
        // dimension sections in the file decide (`use_mrope` in llama.cpp: first two entries > 0)
        let sections = meta.get("bailingmoe3.rope.dimension_sections").and_then(Value::as_array);
        return sections.is_some_and(|a| a.iter().take(2).all(|v| v.as_u64().is_some_and(|n| n > 0)));
    }
    if written_by_llama_cpp(meta) {
        if ADJACENT_ONLY_IN_LLAMA_CPP.contains(&arch) {
            return false;
        }
        if ADJACENT_ONLY_HERE.contains(&arch) {
            return true;
        }
    }
    !matches!(
        arch,
        "llama"
            | "nanbeige"
            | "bitnet"
            | "exaone"
            | "muse-glimmer"
            | "mistral"
            | "deepseek"
            | "deepseek2"
            | "kimi-linear"
            | "longcat-flash"
            | "ernie4_5"
            | "helium"
            | "ernie4_5moe"
            | "llama4"
            | "glm"
            | "glm4"
            | "chatglm"
            | "granite"
            | "minicpm"
            | "gptj"
            | "internlm2"
            | "command-r"
            | "cohere2"
            | "cohere2_moe"
            | "cohere"
    )
}

/// The architecture whose `row_permutation` turns Q/K rows in Hugging Face order (a LoRA adapter) into the row order of this file;
/// `None` when the file keeps the Hugging Face order.
pub(crate) fn adapter_row_order<'a>(meta: &Map<String, Value>, arch: &'a str) -> Option<&'a str> {
    match arch {
        "qwen3next" | "g9v3" => Some(arch),
        "llama" | "nanbeige" | "mistral" | "granite" | "muse-glimmer" | "deepseek" | "exaone" | "minicpm" | "bitnet" | "arcee" | "granitehybrid"
        | "granitemoe" | "olmo" | "smollm3"
            if !split_rotary_pairs(meta, arch) =>
        {
            Some("llama")
        }
        _ => None,
    }
}

/// Base of the rotary embedding when the file does not name one: llama.cpp leaves the key out when the model configuration has no
/// `rope_theta` and then uses 10000; files of this converter without the key mean 1000000.
pub fn default_rope_base(meta: &Map<String, Value>) -> f32 {
    if written_by_llama_cpp(meta) {
        10_000.0
    } else {
        1_000_000.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn meta(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn the_writer_of_the_file_decides_the_rotary_pairs() {
        let own = meta(json!({"general.alignment": 32}));
        for mark in ["general.file_type", "general.quantization_version"] {
            let foreign = meta(json!({mark: 2}));
            for arch in ADJACENT_ONLY_IN_LLAMA_CPP {
                assert!(split_rotary_pairs(&own, arch), "{arch}: own file");
                assert!(!split_rotary_pairs(&foreign, arch), "{arch}: llama.cpp file");
            }
            for arch in ADJACENT_ONLY_HERE {
                assert!(!split_rotary_pairs(&own, arch), "{arch}: own file");
                assert!(split_rotary_pairs(&foreign, arch), "{arch}: llama.cpp file");
            }
            for (arch, split) in [("llama", false), ("granite", false), ("qwen2", true), ("olmo2", true)] {
                assert_eq!((split_rotary_pairs(&own, arch), split_rotary_pairs(&foreign, arch)), (split, split), "{arch}");
            }
        }
    }

    #[test]
    fn the_key_in_the_file_wins() {
        let m = meta(json!({"general.file_type": 7, "smollm3.rope.neox": true, "llama.rope.neox": true}));
        assert!(split_rotary_pairs(&m, "smollm3") && split_rotary_pairs(&m, "llama"));
        assert_eq!(adapter_row_order(&m, "smollm3"), None);
        assert_eq!(adapter_row_order(&m, "llama"), None);
    }

    #[test]
    fn bailingmoe3_pairs_follow_the_dimension_sections() {
        // text files (no sections) read with adjacent pairs by both writers' readers
        for m in [meta(json!({})), meta(json!({"general.file_type": 7})), meta(json!({"bailingmoe3.rope.dimension_sections": [8, 0, 0, 0]}))] {
            assert!(!split_rotary_pairs(&m, "bailingmoe3"));
        }
        // VL files carry sections whose first two entries are positive
        let vl = meta(json!({"bailingmoe3.rope.dimension_sections": [8, 12, 12, 0]}));
        assert!(split_rotary_pairs(&vl, "bailingmoe3"));
        // an explicit key still wins
        let m = meta(json!({"bailingmoe3.rope.dimension_sections": [8, 12, 12, 0], "bailingmoe3.rope.neox": false}));
        assert!(!split_rotary_pairs(&m, "bailingmoe3"));
    }

    #[test]
    fn adapters_follow_the_rows_of_the_file() {
        let (own, foreign) = (meta(json!({})), meta(json!({"general.file_type": 7})));
        assert_eq!((adapter_row_order(&own, "smollm3"), adapter_row_order(&foreign, "smollm3")), (None, Some("llama")));
        assert_eq!((adapter_row_order(&own, "bitnet"), adapter_row_order(&foreign, "bitnet")), (Some("llama"), None));
        assert_eq!((adapter_row_order(&own, "llama"), adapter_row_order(&foreign, "llama")), (Some("llama"), Some("llama")));
        assert_eq!((adapter_row_order(&own, "qwen3"), adapter_row_order(&foreign, "glm4")), (None, None));
    }
}
