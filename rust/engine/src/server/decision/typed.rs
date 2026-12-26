//! lfm3-d1 typed questions: multiple choice, number grids and box/boxes answers.
//!
//! The typed text is written after the instructions of a noul question (the template writes the
//! prompt up to there), then one slot per answer position ends with a colon. Untyped questions
//! (choice/score/noul) read at the last token; typed questions read at their slot colons via
//! `label_pos` offsets. Calibration tables map raw probabilities to calibrated ones
//! (`through`); number answers read quantiles through the swapped estimate table.
use super::*;
use super::parsing::{is_truthy, single_token};

/// (prompt tokens, label groups, option positions, rendered text) of one lone prompt.
pub type LonePrompt = (Vec<i64>, Vec<Vec<u32>>, Vec<usize>, String);

pub const D1_HEAD: &str = "<|startoftext|><|im_start|>user\n";
pub const D1_HEADER: &str = "QUESTION:\n";
pub const D1_ASSISTANT: &str = "<|im_end|>\n<|im_start|>assistant\n";
pub const D1_BOX_INSTANCES: usize = 16;
pub const D1_SET_SIZE: usize = 16;
pub const D1_MAX_OUTPUTS: usize = 256;

/// Values of a number grid (low..high inclusive, `n` values).
pub fn grid_values(low: f64, high: f64, n: usize) -> Vec<f64> {
    if n < 2 {
        return vec![high];
    }
    let step = (high - low) / (n - 1) as f64;
    let mut out: Vec<f64> = (0..n - 1).map(|i| low + i as f64 * step).collect();
    out.push(high);
    out
}

fn is_close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= (1e-9 * a.abs().max(b.abs())).max(tol)
}

/// Label-token groups of a number grid when every value is a number token, else `None`.
pub(super) fn number_groups(question: &Question, tokenizer: &TokenizerBundle, scale: f64) -> Option<Vec<Vec<u32>>> {
    let mut groups = Vec::new();
    for value in grid_values(question.low, question.high, question.n_values) {
        let scaled = value * scale;
        let n = scaled.round();
        if !is_close(n, scaled, 1e-6) || n.abs() > 1e15 {
            return None;
        }
        let text = format!("{}", n as i64);
        let id = single_token(tokenizer, &text)?;
        let mut group = vec![id];
        if let Some(spaced) = single_token(tokenizer, &format!(" {text}")) {
            if spaced != id {
                group.push(spaced);
            }
        }
        groups.push(group);
    }
    Some(groups)
}

/// Break special-token texts in user text with a zero-width space after the first character.
pub fn d1_break(text: &str, spellings: &[String], firsts: &str) -> String {
    let zwsp = "\u{200b}";
    let mut cur = text.to_owned();
    loop {
        let mut out = String::with_capacity(cur.len());
        let mut changed = false;
        let mut i = 0;
        while i < cur.len() {
            let rest = &cur[i..];
            let first = rest.chars().next().unwrap_or('\0');
            let hit = if firsts.contains(first) {
                spellings.iter().find(|s| rest.starts_with(s.as_str()))
            } else {
                None
            };
            match hit {
                Some(spelling) => {
                    let mut chars = spelling.chars();
                    out.push(chars.next().unwrap_or('\0'));
                    out.push_str(zwsp);
                    out.push_str(chars.as_str());
                    i += spelling.len();
                    changed = true;
                }
                None => {
                    out.push(first);
                    i += first.len_utf8();
                }
            }
        }
        cur = out;
        if !changed {
            return cur;
        }
    }
}

pub fn py_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_owned(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_owned(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else {
                n.as_f64().map(py_float).unwrap_or_else(|| n.to_string())
            }
        }
        Value::String(s) => py_quote(s),
        Value::Array(items) => format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        Value::Object(map) => format!("{{{}}}", map.iter().map(|(k, v)| format!("{}: {}", py_quote(k), py_repr(v))).collect::<Vec<_>>().join(", ")),
    }
}

fn py_quote(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::new();
    out.push(quote);
    for c in text.chars() {
        if c == quote || c == '\\' {
            out.push('\\');
            out.push(c);
        } else if c == '\t' {
            out.push_str("\\t");
        } else if c == '\n' {
            out.push_str("\\n");
        } else if c == '\r' {
            out.push_str("\\r");
        } else if (c as u32) < 0x20 || c as u32 == 0x7f {
            out.push_str(&format!("\\x{:02x}", c as u32));
        } else {
            out.push(c);
        }
    }
    out.push(quote);
    out
}

/// Python `repr()` of a float (shortest round-trip digits).
pub fn py_float(v: f64) -> String {
    if v == 0.0 {
        return if v.is_sign_negative() { "-0.0".to_owned() } else { "0.0".to_owned() };
    }
    if !v.is_finite() {
        if v.is_nan() { return "nan".to_owned(); }
        return if v > 0.0 { "inf".to_owned() } else { "-inf".to_owned() };
    }
    for prec in 0..17usize {
        let sci = format!("{:.*e}", prec, v);
        if sci.parse::<f64>().ok() == Some(v) {
            let (mant, exp_s) = sci.split_once('e').unwrap();
            let exp: i32 = exp_s.parse().unwrap_or(0);
            let digits: String = mant.chars().filter(|c| *c != '.' && *c != '-').collect();
            let sign = if mant.starts_with('-') { "-" } else { "" };
            let n = digits.len() as i32;
            if !(-4..16).contains(&exp) {
                let body = if n > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
                return format!("{sign}{body}e{}{:02}", if exp < 0 { "-" } else { "+" }, exp.abs());
            }
            if exp >= n - 1 {
                return format!("{sign}{}{}.0", digits, "0".repeat((exp - (n - 1)) as usize));
            }
            if exp >= 0 {
                let k = (exp + 1) as usize;
                return format!("{sign}{}.{}", &digits[..k], &digits[k..]);
            }
            return format!("{sign}0.{}{}", "0".repeat((-exp - 1) as usize), digits);
        }
    }
    format!("{v}")
}

/// Through increasing calibration knots: linear between, flat past the ends.
pub fn through(knots: &[(f64, f64)], value: f64) -> f64 {
    if knots.is_empty() {
        return value;
    }
    match knots.iter().position(|(raw, _)| value < *raw) {
        None => knots.last().unwrap().1,
        Some(0) => knots.first().unwrap().1,
        Some(i) => {
            let (a, pa) = knots[i - 1];
            let (b, pb) = knots[i];
            pa + (value - a) * (pb - pa) / (b - a)
        }
    }
}

/// Number of prompt positions a question is read at.
pub(super) fn n_positions(question: &Question) -> usize {
    match question.kind {
        QuestionType::Box => 5,
        QuestionType::Boxes => 5 * question.n_blocks,
        _ => {
            if question.multiple {
                question.options.len()
            } else {
                1
            }
        }
    }
}

fn fmt_g(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e6 {
        return format!("{}", v as i64);
    }
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.').to_owned();
    if s == "-0" { "0".to_owned() } else { s }
}

pub(super) fn grid_question(question: &Question) -> Question {
    Question {
        id: String::new(),
        kind: if question.n_values <= 10 { QuestionType::Score } else { QuestionType::Choice },
        instructions: Value::Null,
        options: (0..question.n_values).map(|i| (i.to_string(), Value::Null)).collect(),
        multiple: false,
        low: question.low,
        high: question.high,
        n_values: question.n_values,
        unit: Value::Null,
        n_blocks: 0,
        is_typed_lfm3_codes: true,
    }
}

pub(super) fn yes_no_question() -> Question {
    Question {
        id: String::new(),
        kind: QuestionType::Noul,
        instructions: json!(""),
        options: vec![("true".to_owned(), Value::Null), ("false".to_owned(), Value::Null)],
        multiple: false,
        low: 0.0,
        high: 0.0,
        n_values: 0,
        unit: Value::Null,
        n_blocks: 0,
        is_typed_lfm3_codes: true,
    }
}

/// The typed text after the instructions, plus slot end offsets (byte positions in the full text).
pub(super) fn typed_text(
    question: &Question,
    tokenizer: &TokenizerBundle,
    model: &DecisionModel,
    _has_media: bool,
    want_slots: bool,
) -> Result<(String, Vec<usize>), String> {
    let spellings = &model.quoted;
    let firsts: String = {
        let mut f = String::new();
        for s in spellings.iter() {
            if let Some(c) = s.chars().next() {
                if !f.contains(c) {
                    f.push(c);
                }
            }
        }
        f
    };
    let user = |value: &Value| -> String {
        let text = py_text(value);
        d1_break(&text, spellings, &firsts)
    };
    let with_slots = |mut text: String, names: &[String]| -> (String, Vec<usize>) {
        text.push_str(D1_ASSISTANT);
        text.push_str(&model.d1_lead);
        let mut ends = Vec::new();
        for (i, name) in names.iter().enumerate() {
            if i > 0 {
                text.push('\n');
            }
            text.push_str(name);
            text.push(':');
            ends.push(text.len());
        }
        (text, ends)
    };
    if question.kind == QuestionType::Number {
        let low = fmt_g(question.low);
        let high = fmt_g(question.high);
        let denom = (question.n_values.saturating_sub(1)).max(1) as f64;
        let step = fmt_g((question.high - question.low) / denom);
        let unit = if question.unit.is_null() { String::new() } else { format!(" {}", user(&question.unit)) };
        if number_groups(question, tokenizer, 1.0).is_some() {
            return Ok((format!("\n\nEstimate from {low} to {high}{unit}, in steps of {step}. Reply with the number only.{}{}", D1_ASSISTANT, model.d1_lead), Vec::new()));
        }
        let grid_q = grid_question(question);
        let codes = DecisionModel::d1_labels(&grid_q, tokenizer)?;
        let first = codes.first().map(|c| c.0.as_str()).unwrap_or_default();
        let last = codes.last().map(|c| c.0.as_str()).unwrap_or_default();
        return Ok((
            format!(
                "\n\nEstimate from {low} to {high}{unit} on {} equally spaced values, step {step}: {first} is {low}, {last} is {high}. Reply with the code only.{}{}",
                question.n_values, D1_ASSISTANT, model.d1_lead
            ),
            Vec::new(),
        ));
    }
    if matches!(question.kind, QuestionType::Box | QuestionType::Boxes) {
        if model.edge_groups.is_empty() {
            return Err("this model does not support box questions".into());
        }
        let edges = ["top", "bottom", "left", "right"];
        let legend = if model.edge_codes.is_empty() {
            "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge.".to_owned()
        } else {
            format!(
                "Each edge is a code on a {}-value scale: {} is 0 (top or left), {} is 1 (bottom or right). Values are equally spaced.",
                model.edge_codes.len(),
                model.edge_codes.first().cloned().unwrap_or_default(),
                model.edge_codes.last().cloned().unwrap_or_default()
            )
        };
        if question.kind == QuestionType::Box {
            let names: Vec<String> = std::iter::once("present".to_owned()).chain(edges.iter().map(|e| e.to_string())).collect();
            let kind_word = if model.edge_codes.is_empty() { "number" } else { "code" };
            let (text, ends) = with_slots(
                format!("\n\nPresence is yes or no. {legend} Reply with yes or no at present, then one {kind_word} at top, bottom, left and right."),
                &names,
            );
            return Ok((text, if want_slots { ends } else { Vec::new() }));
        }
        let mut names = Vec::new();
        for k in 1..=question.n_blocks {
            names.push(format!("present {k}"));
            for e in edges {
                names.push(format!("{e} {k}"));
            }
        }
        let (mut text, ends) = with_slots(
            format!(
                "\n\nEvery one of them, {D1_BOX_INSTANCES} at most, in reading order (left edge, then top). Present k is yes when there are at least k. {legend} Reply with yes or no at each present, then its top, bottom, left and right."
            ),
            &names,
        );
        if question.n_blocks < D1_BOX_INSTANCES {
            let tail = format!("{text}\n");
            if let Ok(ids) = tokenizer.encode_without_bos(&tail) {
                if let Some(last) = ids.last() {
                    let piece = tokenizer.decode(&[*last], true)?;
                    if let Some(at) = piece.find(':') {
                        if piece[at + 1..].chars().all(|c| matches!(c, ' ' | '\t' | '\n')) {
                            text.push('\n');
                        }
                    }
                }
            }
        }
        return Ok((text, if want_slots { ends } else { Vec::new() }));
    }
    debug_assert!(question.multiple);
    let mut lines = String::new();
    let mut names = Vec::new();
    for (key, description) in &question.options {
        let name = d1_break(&serde_json::to_string(key).map_err(|e| e.to_string())?, spellings, &firsts);
        let desc_text = if is_truthy(description) { user(description) } else { user(&json!(key)) };
        if !lines.is_empty() {
            lines.push('\n');
        }
        lines.push_str(&format!("{name}: {desc_text}"));
        names.push(name);
    }
    let (text, ends) = with_slots(format!("\n\nOptions:\n{lines}\n\nReply with yes or no for each option."), &names);
    Ok((text, if want_slots { ends } else { Vec::new() }))
}

/// Readout groups and offsets (from the last token) of a typed slot question.
/// `tail` is the tokenised text from the last assistant header; `slot_ends` are byte offsets
/// into the full prompt (the same coordinate system as `tail`'s start is handled by the caller
/// passing ends relative to the tail).
pub(super) fn readout(
    model: &DecisionModel,
    question: &Question,
    tokenizer: &TokenizerBundle,
    slot_ends_rel: &[usize],
    tail_tokens: &[u32],
) -> Result<(Vec<Vec<u32>>, Vec<i64>), String> {
    if question.kind == QuestionType::Number {
        let groups = match number_groups(question, tokenizer, 1.0) {
            Some(g) => g,
            None => DecisionModel::d1_labels(&grid_question(question), tokenizer)?.into_iter().map(|(_, g)| g).collect(),
        };
        let n = groups.len();
        return Ok((groups, vec![0; n]));
    }
    if !question.is_typed() {
        let groups = DecisionModel::d1_labels(question, tokenizer)?.into_iter().map(|(_, g)| g).collect::<Vec<_>>();
        let n = groups.len();
        return Ok((groups, vec![0; n]));
    }
    // Token end offsets in the tail text, by progressive decoding.
    let mut ends: Vec<usize> = Vec::with_capacity(tail_tokens.len());
    let mut acc: Vec<u32> = Vec::new();
    for &tok in tail_tokens {
        acc.push(tok);
        ends.push(tokenizer.decode(&acc, false)?.len());
    }
    let tail_text = tokenizer.decode(tail_tokens, false)?;
    let yes_no: Vec<Vec<u32>> = DecisionModel::d1_labels(&yes_no_question(), tokenizer)?.into_iter().map(|(_, g)| g).collect();
    let mut groups = Vec::new();
    let mut offsets = Vec::new();
    for (k, end) in slot_ends_rel.iter().enumerate() {
        let pos = *end;
        if pos == 0 || pos > tail_text.len() || tail_text.as_bytes().get(pos - 1) != Some(&b':') {
            return Err("unexpected tokens of the decision prompt".into());
        }
        let j = ends.iter().position(|e| *e >= pos).ok_or("unexpected tokens of the decision prompt")?;
        // The rest of the colon token must be whitespace.
        let is_edge = matches!(question.kind, QuestionType::Box | QuestionType::Boxes) && k % 5 != 0;
        let slot_groups: &[Vec<u32>] = if is_edge { &model.edge_groups } else { &yes_no };
        for g in slot_groups {
            groups.push(g.clone());
            offsets.push(j as i64 - (tail_tokens.len() as i64 - 1));
        }
    }
    Ok((groups, offsets))
}

fn softmax(scores: &[f64]) -> Vec<f64> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut p: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f64 = p.iter().sum();
    if sum > 0.0 {
        for v in &mut p {
            *v /= sum;
        }
    }
    p
}

fn box_ordered(a: f64, b: f64, step: f64) -> (f64, f64) {
    if a < b {
        return (a, b);
    }
    let half = step / 2.0;
    let middle = ((a + b) / 2.0).clamp(half, 1.0 - half);
    (middle - half, middle + half)
}

fn box_rectangle(edges: [f64; 4], step: f64) -> [f64; 4] {
    let (top, bottom) = box_ordered(edges[0], edges[1], step);
    let (left, right) = box_ordered(edges[2], edges[3], step);
    [top, bottom, left, right]
}

fn box_iou(a: [f64; 4], b: [f64; 4]) -> f64 {
    let overlap = ((a[1].min(b[1]) - a[0].max(b[0])).max(0.0)) * ((a[3].min(b[3]) - a[2].max(b[2])).max(0.0));
    let area = |b: [f64; 4]| (b[1] - b[0]) * (b[3] - b[2]);
    overlap / (area(a) + area(b) - overlap).max(1e-30)
}

fn halton(index: usize, base: usize) -> f64 {
    let mut u = 0.0;
    let mut scale = 1.0f64;
    let mut j = index;
    while j > 0 {
        scale /= base as f64;
        u += (j % base) as f64 * scale;
        j /= base;
    }
    u
}

fn box_confidence(edges: &[Vec<f64>; 4], bx: [f64; 4], values: &[f64], step: f64) -> f64 {
    let mut cdfs: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for k in 0..4 {
        let mut mass = 0.0;
        for p in &edges[k] {
            mass += p;
            cdfs[k].push(mass);
        }
    }
    let bases = [2usize, 3, 5, 7];
    let mut hits = 0usize;
    for i in 1..=512usize {
        let mut drawn = [0.0; 4];
        for k in 0..4 {
            let u = halton(i, bases[k]);
            let at = cdfs[k].partition_point(|m| *m < u).min(values.len().saturating_sub(1));
            drawn[k] = values[at];
        }
        if box_iou(box_rectangle(drawn, step), bx) >= 0.5 {
            hits += 1;
        }
    }
    hits as f64 / 512.0
}

fn box_json(b: [f64; 4]) -> Value {
    json!({"top": b[0], "bottom": b[1], "left": b[2], "right": b[3]})
}

/// Format a typed answer from raw scores (no temperature), through its calibration table.
pub(super) fn format_typed(model: &DecisionModel, question: &Question, scores: &[f64]) -> Result<Value, String> {
    let table = |name: &str| model.spec.calibration.get(name).cloned().unwrap_or_default();
    if matches!(question.kind, QuestionType::Box | QuestionType::Boxes) {
        let n_values = model.edge_values;
        if n_values < 2 {
            return Err("this model does not support box questions".into());
        }
        let values = grid_values(0.0, if model.edge_codes.is_empty() { 0.999 } else { 1.0 }, n_values);
        let step = (values.last().copied().unwrap_or(1.0) - values.first().copied().unwrap_or(0.0)) / (n_values - 1) as f64;
        let n_block = 2 + 4 * n_values;
        let read_block = |s: &[f64], b: usize| -> ([Vec<f64>; 4], [f64; 4]) {
            let mut edges: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut bx = [0.0; 4];
            for k in 0..4 {
                let start = b * n_block + 2 + k * n_values;
                edges[k] = softmax(&s[start..start + n_values]);
                let mut mass = 0.0;
                bx[k] = *values.last().unwrap_or(&1.0);
                for (i, &p) in edges[k].iter().enumerate() {
                    mass += p;
                    if mass >= 0.5 {
                        bx[k] = values[i];
                        break;
                    }
                }
            }
            (edges, box_rectangle(bx, step))
        };
        let p_present = |s: &[f64], b: usize| softmax(&s[b * n_block..b * n_block + 2])[0];
        if question.kind == QuestionType::Box {
            let found = through(&table("found:box"), p_present(scores, 0));
            if found < 0.5 {
                return Ok(json!({"type": "box", "box": Value::Null, "found": found, "confidence": 0.0}));
            }
            let (edges, bx) = read_block(scores, 0);
            return Ok(json!({
                "type": "box",
                "box": box_json(bx),
                "found": found,
                "confidence": through(&table("box"), box_confidence(&edges, bx, &values, step)),
            }));
        }
        let mut presence = Vec::new();
        let mut found_boxes: Vec<([f64; 4], Value)> = Vec::new();
        let mut below = 1.0f64;
        let mut cut = false;
        for b in 0..question.n_blocks {
            below = below.min(through(&table("found:boxes"), p_present(scores, b)));
            presence.push(below);
            cut = cut || below < 0.5;
            if !cut {
                let (edges, bx) = read_block(scores, b);
                found_boxes.push((bx, json!({
                    "box": box_json(bx),
                    "found": below,
                    "confidence": through(&table("boxes"), box_confidence(&edges, bx, &values, step)),
                })));
            }
        }
        found_boxes.sort_by(|a, b| a.0[2].total_cmp(&b.0[2]).then(a.0[0].total_cmp(&b.0[0])));
        let boxes: Vec<Value> = found_boxes.iter().map(|(_, v)| v.clone()).collect();
        let count = boxes.len();
        return Ok(json!({
            "type": "boxes",
            "boxes": boxes,
            "count": count,
            "at_least": count > 0 && count == question.n_blocks,
            "presence": presence,
        }));
    }
    if question.multiple {
        let tab = table("multiple");
        let mut choices = Vec::new();
        let mut probabilities = Map::new();
        for (i, (key, _)) in question.options.iter().enumerate() {
            let p = through(&tab, 1.0 / (1.0 + (scores[2 * i + 1] - scores[2 * i]).exp()));
            if p >= 0.5 {
                choices.push(json!(key));
            }
            probabilities.insert(key.clone(), json!(p));
        }
        return Ok(json!({"type": "choice", "choices": choices, "probabilities": probabilities}));
    }
    // number
    let mut tab = table("estimate");
    for knot in &mut tab {
        std::mem::swap(&mut knot.0, &mut knot.1);
    }
    let probs = softmax(scores);
    let values = grid_values(question.low, question.high, question.n_values);
    let levels = [through(&tab, 0.1), through(&tab, 0.5), through(&tab, 0.9)];
    let mut quantiles = [values.last().copied().unwrap_or(0.0); 3];
    let mut is_set = [false; 3];
    let mut mass = 0.0;
    for (i, &p) in probs.iter().enumerate() {
        mass += p;
        for k in 0..3 {
            if !is_set[k] && mass >= levels[k] {
                quantiles[k] = values[i];
                is_set[k] = true;
            }
        }
    }
    Ok(json!({"type": "number", "number": quantiles[1], "interval": [quantiles[0], quantiles[2]], "unit": question.unit}))
}

/// Split questions into packed sets (ends are exclusive indices), as `split_sets` does.
pub(super) fn split_sets(questions: &[Question], params: &DecisionParams, n_tokens: &[usize], n_ubatch: usize) -> Result<Vec<usize>, String> {
    if n_tokens.len() != questions.len() + 1 {
        return Err("missing token counts for the packed set".into());
    }
    let n_max_positions = |set_size: usize| -> usize {
        let mut worst = 0;
        let mut i = 0;
        while i < questions.len() {
            let n: usize = questions[i..(i + set_size).min(questions.len())].iter().map(n_positions).sum();
            worst = worst.max(n);
            i += set_size;
        }
        worst
    };
    let fits_ubatch = |set_size: usize| -> bool {
        if n_tokens.is_empty() || n_ubatch == 0 {
            return true;
        }
        let mut i = 0;
        while i < questions.len() {
            let mut n = n_tokens[0];
            for idx in i..(i + set_size).min(questions.len()) {
                n += n_tokens[idx + 1];
            }
            if n > n_ubatch {
                return false;
            }
            i += set_size;
        }
        true
    };
    let mut set_size = if params.set_size > 0 { params.set_size } else { D1_SET_SIZE };
    while set_size > 1 && n_max_positions(set_size) > D1_MAX_OUTPUTS {
        if params.set_size > 0 {
            return Err(format!("the questions of a set are read at more than {D1_MAX_OUTPUTS} positions, use a smaller \"set_size\""));
        }
        set_size -= 1;
    }
    while params.set_size == 0 && set_size > 1 && !fits_ubatch(set_size) {
        set_size -= 1;
    }
    let mut ends = Vec::new();
    let mut i = set_size;
    while i < questions.len() {
        ends.push(i);
        i += set_size;
    }
    ends.push(questions.len());
    Ok(ends)
}

/// The "I don't know" option of a choice question, if any (index).
pub(super) fn abstain_option(question: &Question) -> Option<usize> {
    let idk = ["i don't know", "i do not know", "i don't know the answer", "i do not know the answer"];
    for (i, (key, description)) in question.options.iter().enumerate() {
        let source = if is_truthy(description) { py_text(description) } else { key.clone() };
        let mut text = source.trim().to_lowercase().replace('\u{2019}', "'");
        while text.ends_with('.') || text.ends_with('!') {
            text.pop();
        }
        if idk.contains(&text.as_str()) {
            return Some(i);
        }
    }
    None
}

/// One packed prompt (a set of questions) for the whole-prompt pass.
pub struct PackedRead {
    pub prompt: Vec<i64>,
    /// Label groups flattened, with the position each output is read at.
    pub groups: Vec<Vec<u32>>,
    pub positions: Vec<usize>,
    /// Attention scopes per prompt token.
    pub scopes: Vec<i32>,
}

/// The lone prompt of one question (untyped) or its typed form, tokenised.
pub(super) fn lone_prompt(
    model: &DecisionModel,
    state: &Value,
    questions: &[Question],
    question: &Question,
    tokenizer: &TokenizerBundle,
) -> Result<LonePrompt, String> {
    if question.is_typed() {
        let mut q2 = question.clone();
        q2.kind = QuestionType::Noul;
        q2.multiple = false;
        let opts = vec![("true".to_owned(), Value::Null), ("false".to_owned(), Value::Null)];
        let mut head_q = question.clone();
        head_q.kind = QuestionType::Noul;
        head_q.multiple = false;
        head_q.options = opts;
        head_q.instructions = question.instructions.clone();
        let head = model.render_prompt(state, questions, &head_q, 0, tokenizer)?;
        if !head.ends_with(&model.d1_noul_tail) {
            return Err("unexpected layout of the decision prompt".into());
        }
        let prefix = &head[..head.len() - model.d1_noul_tail.len()];
        let (typed, _ends) = typed_text(question, tokenizer, model, false, false)?;
        let text = format!("{prefix}{typed}");
        let tokens: Vec<i64> = tokenizer.encode_without_bos(&text)?.into_iter().map(i64::from).collect();
        // Readout offsets from the typed text slots.
        let (groups, offsets) = readout_for(model, question, tokenizer, &text)?;
        let positions: Vec<usize> = offsets.iter().map(|o| (tokens.len() as i64 - 1 + o) as usize).collect();
        return Ok((tokens, groups, positions, text));
    }
    let text = model.render_prompt(state, questions, question, 0, tokenizer)?;
    let tokens: Vec<i64> = tokenizer.encode_without_bos(&text)?.into_iter().map(i64::from).collect();
    let groups: Vec<Vec<u32>> = DecisionModel::d1_labels(question, tokenizer)?.into_iter().map(|(_, g)| g).collect();
    let n = groups.len();
    let last = tokens.len().saturating_sub(1);
    Ok((tokens, groups, vec![last; n], text))
}

fn readout_for(model: &DecisionModel, question: &Question, tokenizer: &TokenizerBundle, full_text: &str) -> Result<(Vec<Vec<u32>>, Vec<i64>), String> {
    if question.kind == QuestionType::Number {
        let groups = match number_groups(question, tokenizer, 1.0) {
            Some(g) => g,
            None => DecisionModel::d1_labels(&grid_question(question), tokenizer)?.into_iter().map(|(_, g)| g).collect(),
        };
        let n = groups.len();
        return Ok((groups, vec![0; n]));
    }
    // Typed slots live after the last assistant header.
    let pos_tail = full_text.rfind(D1_ASSISTANT).unwrap_or(0);
    let tail_text = &full_text[pos_tail..];
    let (_t, ends_owned) = typed_text(question, tokenizer, model, false, true)?;
    // ends_owned are offsets inside the typed text; shift them into tail coordinates.
    let typed_start = full_text.len() - _t.len();
    let rel: Vec<usize> = ends_owned.iter().map(|e| e + typed_start - pos_tail).collect();
    let tail_tokens: Vec<u32> = tokenizer.encode_without_bos(tail_text)?;
    readout(model, question, tokenizer, &rel, &tail_tokens)
}

/// Reads for the legacy-shaped handler: one `Read` per prompt with flat groups and positions
/// encoded in `options` (positions), so the whole-prompt runner can use them directly.
pub(super) fn reads(
    model: &DecisionModel,
    state: &Value,
    questions: &[Question],
    question: &Question,
    tokenizer: &TokenizerBundle,
) -> Result<Vec<Read>, String> {
    let (tokens, groups, positions, _text) = lone_prompt(model, state, questions, question, tokenizer)?;
    Ok(vec![Read { prompt: tokens, groups, options: positions }])
}

/// Pack a set of questions after the shared state, exactly as `fill_task_set` does:
/// the first question is its lone prompt; the suffix of every question is the lone prompt
/// rendered with an empty state minus the head; later pieces are the header plus suffix.
pub(super) fn pack_set(
    model: &DecisionModel,
    state: &Value,
    set: &[Question],
    all: &[Question],
    tokenizer: &TokenizerBundle,
) -> Result<PackedRead, String> {
    debug_assert!(!set.is_empty());
    let suffix_of = |q: &Question| -> Result<String, String> {
        let lone = model.render_prompt(&Value::Null, all, q, 0, tokenizer)?;
        if !lone.starts_with(D1_HEAD) {
            return Err("unexpected layout of the decision prompt".into());
        }
        Ok(lone[D1_HEAD.len()..].to_owned())
    };
    // First question: its lone prompt with the real state.
    let (mut tokens, mut groups, mut positions, _text) = lone_prompt(model, state, all, &set[0], tokenizer)?;
    let first_suffix = tokenizer.encode_without_bos(&suffix_of(&set[0])?)?.into_iter().map(i64::from).collect::<Vec<i64>>();
    if first_suffix.len() >= tokens.len() {
        return Err("unexpected layout of the decision prompt".into());
    }
    if tokens[tokens.len() - first_suffix.len()..] != first_suffix[..] {
        return Err("unexpected layout of the decision prompt".into());
    }
    let mut scopes = vec![0i32; tokens.len()];
    for s in scopes.iter_mut().skip(tokens.len() - first_suffix.len()) {
        *s = 1;
    }
    for (k, question) in set.iter().enumerate().skip(1) {
        let suffix = suffix_of(question)?;
        let text = if state.is_null() { suffix.clone() } else { format!("{D1_HEADER}{suffix}") };
        let piece: Vec<i64> = tokenizer.encode_without_bos(&text)?.into_iter().map(i64::from).collect();
        tokens.extend_from_slice(&piece);
        scopes.resize(tokens.len(), (k + 1) as i32);
        // Offsets are read against the lone prompt of this question (empty state) piece by piece:
        // llama.cpp appends the readout of the question against its own piece end.
        let (q_groups, q_offsets) = readout_offsets(model, question, tokenizer, &suffix)?;
        for (g, off) in q_groups.iter().zip(&q_offsets) {
            groups.push(g.clone());
            positions.push((tokens.len() as i64 - 1 + *off) as usize);
        }
    }
    Ok(PackedRead { prompt: tokens, groups, positions, scopes })
}

/// Readout groups and offsets (from the last token) of a question inside its lone suffix text.
fn readout_offsets(model: &DecisionModel, question: &Question, tokenizer: &TokenizerBundle, suffix: &str) -> Result<(Vec<Vec<u32>>, Vec<i64>), String> {
    if question.kind == QuestionType::Number {
        let groups = match number_groups(question, tokenizer, 1.0) {
            Some(g) => g,
            None => DecisionModel::d1_labels(&grid_question(question), tokenizer)?.into_iter().map(|(_, g)| g).collect(),
        };
        let n = groups.len();
        return Ok((groups, vec![0; n]));
    }
    if !question.is_typed() {
        let groups = DecisionModel::d1_labels(question, tokenizer)?.into_iter().map(|(_, g)| g).collect::<Vec<_>>();
        let n = groups.len();
        return Ok((groups, vec![0; n]));
    }
    // Typed slots: the colon token of each slot inside the suffix tokenised alone.
    let suffix_tokens: Vec<u32> = tokenizer.encode_without_bos(suffix)?;
    let (typed, ends_owned) = typed_text(question, tokenizer, model, false, true)?;
    let typed_start = suffix.len() - typed.len();
    let rel: Vec<usize> = ends_owned.iter().map(|e| e + typed_start).collect();
    readout(model, question, tokenizer, &rel, &suffix_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_values_span_the_range_with_the_step() {
        assert_eq!(grid_values(0.0, 1.0, 5), vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(grid_values(2.0, 3.0, 2), vec![2.0, 3.0]);
        assert_eq!(grid_values(0.0, 1.0, 1), vec![1.0]);
        assert_eq!(grid_values(0.0, 1.0, 0), vec![1.0]);
    }

    #[test]
    fn py_float_matches_python_repr() {
        assert_eq!(py_float(0.5), "0.5");
        assert_eq!(py_float(2.0), "2.0");
        assert_eq!(py_float(10.0), "10.0");
        assert_eq!(py_float(0.1), "0.1");
        assert_eq!(py_float(100.0), "100.0");
        assert_eq!(py_float(1e16), "1e+16");
        assert_eq!(py_float(1.5e-5), "1.5e-05");
    }

    #[test]
    fn through_interpolates_knots_and_clamps() {
        let knots = [(0.0, 0.0), (1.0, 2.0), (3.0, 2.0)];
        assert_eq!(through(&knots, 0.5), 1.0);
        assert_eq!(through(&knots, 2.0), 2.0);
        assert_eq!(through(&knots, -1.0), 0.0);
        assert_eq!(through(&knots, 9.0), 2.0);
    }

    #[test]
    fn halton_sequence() {
        assert!((halton(1, 2) - 0.5).abs() < 1e-12);
        assert!((halton(2, 2) - 0.25).abs() < 1e-12);
        assert!((halton(3, 2) - 0.75).abs() < 1e-12);
        assert!((halton(1, 3) - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn box_geometry() {
        assert_eq!(box_ordered(0.2, 0.8, 0.1), (0.2, 0.8));
        let (lo, hi) = box_ordered(0.8, 0.2, 0.1);
        assert_eq!((lo, hi), (0.45, 0.55));
        let a = [0.0, 1.0, 0.0, 1.0];
        assert!((box_iou(a, a) - 1.0).abs() < 1e-12);
        assert_eq!(box_iou(a, [2.0, 3.0, 2.0, 3.0]), 0.0);
        assert_eq!(box_rectangle([0.8, 0.2, 0.9, 0.1], 0.1), [0.45, 0.55, 0.45, 0.55]);
    }
}
