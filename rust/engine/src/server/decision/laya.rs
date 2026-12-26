//! LAYA prompt layout (`fill_task_laya` in llama.cpp): cut the rendered prompt to the head
//! budget, and map a question type to its decision-head column (choice, score, noul).
/// LAYA prompt layout after `fill_task_laya`: token ids plus marker positions.
pub struct LayaLayout {
    pub tokens: Vec<u32>,
    pub markers: Vec<usize>,
}

/// Cut a rendered LAYA prompt to the head budget exactly as llama.cpp `fill_task_laya` does:
/// `[cls] question [sep] ([mask] option)* [sep] state [sep]`, head = question + options.
pub fn laya_layout(tokens: &[u32], marker: u32, sep: u32, n_options: usize, max_head_tokens: usize, max_option_tokens: usize) -> Result<LayaLayout, String> {
    let invalid = || "unexpected layout of the decision prompt".to_string();
    let markers: Vec<usize> = tokens.iter().enumerate().filter(|(_, t)| **t == marker).map(|(i, _)| i).collect();
    if markers.len() != n_options || markers.is_empty() || markers[0] < 2 || tokens[markers[0] - 1] != sep || tokens.last() != Some(&sep) {
        return Err(invalid());
    }
    let head_end = markers[0] - 1;
    let opts_end = tokens[markers.last().copied().unwrap()..].iter().position(|t| *t == sep).map(|p| p + markers.last().copied().unwrap()).ok_or_else(invalid)?;
    if opts_end + 1 >= tokens.len() {
        return Err(invalid());
    }
    let mut options: Vec<Vec<u32>> = Vec::with_capacity(n_options);
    for i in 0..n_options {
        let end = if i + 1 < n_options { markers[i + 1] } else { opts_end };
        options.push(tokens[markers[i]..end].to_vec());
    }
    let set_max = |options: &mut [Vec<u32>], n_max: usize| -> usize {
        let mut total = 0;
        for opt in options.iter_mut() {
            opt.truncate(n_max);
            total += opt.len();
        }
        total
    };
    let mut n_options_tokens = set_max(&mut options, max_option_tokens + 1);
    if n_options_tokens + 16 > max_head_tokens {
        n_options_tokens = set_max(&mut options, ((max_head_tokens.saturating_sub(16.min(max_head_tokens))) / n_options.max(1)).max(4));
    }
    let n_question_max = (max_head_tokens.saturating_sub(n_options_tokens.min(max_head_tokens))).max(8);
    let mut out = Vec::new();
    out.push(tokens[0]);
    let q_end = (1 + n_question_max).min(head_end);
    if q_end > 1 {
        out.extend_from_slice(&tokens[1..q_end]);
    }
    out.push(sep);
    let mut new_markers = Vec::with_capacity(n_options);
    for opt in &options {
        new_markers.push(out.len());
        out.extend_from_slice(opt);
    }
    out.extend_from_slice(&tokens[opts_end..]);
    Ok(LayaLayout { tokens: out, markers: new_markers })
}

/// Map a question type to its decision-head column (choice, score, noul).
pub(super) fn type_column(kind: super::QuestionType) -> usize {
    match kind {
        super::QuestionType::Choice => 0,
        super::QuestionType::Score => 1,
        _ => 2,
    }
}

