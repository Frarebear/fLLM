//! Shared pieces of the transformer decision heads (LAYA, LFM2-d1-omni, CLEF, vllm-decision2):
//! tensor loading helpers and the biased LayerNorm / transformer block / scorer they share.
//! Each head lives in its own file (`laya`, `lfm2`, `clef`, `span`); the request handlers for
//! the joint and span kinds live in `answers`.
use fllm_gguf_probe::MappedGguf;
pub(super) fn tensor(mapping: &MappedGguf, name: &str) -> Result<Vec<f32>, String> {
    let info = mapping
        .index()
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let count = usize::try_from(info.dimensions.iter().product::<u64>()).map_err(|_| format!("tensor {name} is too large"))?;
    crate::compute::dequantize(mapping.tensor_bytes(name)?, info.type_id, count).map_err(|e| format!("tensor {name}: {e}"))
}


pub(super) fn has_tensor(mapping: &MappedGguf, name: &str) -> bool {
    mapping.index().tensors.iter().any(|t| t.name == name)
}

pub(super) fn rows_of(mapping: &MappedGguf, name: &str) -> Option<usize> {
    mapping.index().tensors.iter().find(|t| t.name == name).map(|t| t.dimensions.iter().skip(1).product::<u64>() as usize)
}

/// LayerNorm with weight and bias (the decision head norms carry both).
#[derive(Clone)]
pub struct HeadNorm {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub eps: f32,
}

impl HeadNorm {
    pub(super) fn load(mapping: &MappedGguf, base: &str, hidden: usize, eps: f32) -> Result<Self, String> {
        let weight = tensor(mapping, &format!("{base}.weight"))?;
        if weight.len() != hidden {
            return Err(format!("invalid {base} dimensions"));
        }
        let bias = if has_tensor(mapping, &format!("{base}.bias")) {
            let b = tensor(mapping, &format!("{base}.bias"))?;
            if b.len() != hidden {
                return Err(format!("invalid {base} bias dimensions"));
            }
            b
        } else {
            vec![0.0; hidden]
        };
        Ok(Self { weight, bias, eps })
    }

    pub fn apply(&self, x: &mut [f32]) {
        crate::rust_decoder::layer_norm(x, &self.weight, Some(&self.bias), self.eps);
    }
}

