//! DecisionModel construction and prompt rendering.
use super::*;
use super::parsing::*;
use super::passes::{choice_confidence, entropy_confidence, kev_text, score_confidence};

impl DecisionModel {
    pub fn new(spec: &DecisionSpec, tokenizer: &TokenizerBundle, mapping: Option<Arc<MappedGguf>>) -> Result<Self, String> {
        let kind = Kind::parse(&spec.type_name).ok_or_else(|| format!("decision models of type {:?} are not supported yet", spec.type_name))?;
        if spec.template.is_empty() {
            return Err("the decision model has no \"systemone\" template".into());
        }
        // Only the head kinds read tensors from the mapping; label kinds work without one
        // (the in-memory test models have none).
        let needs_mapping = matches!(kind, Kind::Laya | Kind::Lfm2D1Omni | Kind::Clef | Kind::ClefOmni | Kind::VllmDecision2 | Kind::GraniteSwitch) || kind.is_lfm3();
        let mapping: Option<Arc<MappedGguf>> = match mapping {
            Some(m) => {
                // Head loaders read canonical tensor names (e.g. LFM2 ShortConv renames and the
                // shortconv.kernel default): apply the llama.cpp view to the shared mapping.
                let viewed = crate::llamacpp_gguf::view_ref(&m)?;
                Some(Arc::new(viewed))
            }
            None if needs_mapping => return Err("the decision model needs its GGUF mapping for its head weights".into()),
            None => None,
        };
        let mut labels: Vec<(u32, String)> = Vec::new();
        match kind {
            Kind::OpenJev => {
                for c in ('A'..='Z').chain('a'..='z') {
                    let text = c.to_string();
                    let id = single_token(tokenizer, &text).ok_or_else(|| format!("decision label {text:?} is not a single token"))?;
                    labels.push((id, text));
                }
            }
            Kind::Lev | Kind::Nimble | Kind::PplxDecider => {
                let pairs = ('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}")));
                for text in ('A'..='Z').map(String::from).chain(pairs) {
                    if labels.len() == 255 {
                        break;
                    }
                    if let Some(id) = single_token(tokenizer, &text) {
                        labels.push((id, text));
                    }
                }
            }
            Kind::H2oLightning => {
                for text in &spec.labels {
                    match single_token(tokenizer, text) {
                        Some(id) if labels.iter().all(|(other, _)| *other != id) => labels.push((id, text.clone())),
                        _ => return Err(format!("decision label {text:?} is not a single distinct token")),
                    }
                }
            }
            Kind::Lfm2D1 | Kind::Kev | Kind::MiniCpmOcrJev => {}
            Kind::VllmD3 => {
                // Label codes A..Z then AA..ZZ (single tokens only), like lev/nimble.
                let pairs = ('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}")));
                for text in ('A'..='Z').map(String::from).chain(pairs) {
                    if labels.len() == 255 {
                        break;
                    }
                    if let Some(id) = single_token(tokenizer, &text) {
                        labels.push((id, text));
                    }
                }
            }
            Kind::Nemotron => {
                for text in &spec.labels {
                    match single_token(tokenizer, text) {
                        Some(id) if labels.iter().all(|(other, _)| *other != id) => labels.push((id, text.clone())),
                        _ => return Err(format!("decision label {text:?} is not a single distinct token")),
                    }
                }
            }
            Kind::GraniteSwitch => {
                // Label codes A..Z then AA..ZZ (single tokens only), like lev/nimble.
                let pairs = ('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}")));
                for text in ('A'..='Z').map(String::from).chain(pairs) {
                    if labels.len() == 255 {
                        break;
                    }
                    if let Some(id) = single_token(tokenizer, &text) {
                        labels.push((id, text));
                    }
                }
            }
            Kind::Laya | Kind::Lfm3D1 | Kind::Lfm3D1Omni | Kind::Clef | Kind::ClefOmni | Kind::VllmDecision2 | Kind::Lfm2D1Omni => {}
        }
        let option_end = if kind == Kind::Kev { tokenizer.special_token_id("<|box_end|>") } else { None };
        if kind == Kind::Kev && (option_end.is_none() || spec.head.as_ref().is_none_or(|h| h.bias.len() < 2)) {
            return Err("the decision model has no <|box_end|> token or no cls.output head".into());
        }
        let max_options = if matches!(kind, Kind::Lfm2D1 | Kind::Kev | Kind::Laya | Kind::Lfm3D1 | Kind::Lfm3D1Omni | Kind::Clef | Kind::ClefOmni | Kind::VllmDecision2 | Kind::Lfm2D1Omni | Kind::MiniCpmOcrJev) { 255 } else { labels.len() };
        if max_options < 2 {
            return Err("the decision model has too few labels".into());
        }
        let mut quoted = if matches!(kind, Kind::H2oLightning) {
            tokenizer.special_texts()
        } else if kind.is_lfm3() {
            // lfm3-d1: the texts of the control tokens (broken with a zero-width space in the input).
            tokenizer.special_texts()
        } else {
            Vec::new()
        };
        quoted.sort_by_key(|s| std::cmp::Reverse(s.len()));
        let marker = if matches!(kind, Kind::Laya | Kind::Lfm2D1Omni | Kind::Nemotron) {
            tokenizer.mask_token_id().or_else(|| tokenizer.special_token_id("<|mask|>")).or_else(|| tokenizer.special_token_id("[MASK]")).or_else(|| tokenizer.special_token_id("<mask>"))
        } else {
            None
        };
        let sep = if kind == Kind::Laya {
            tokenizer.sep_token_id().or_else(|| tokenizer.special_token_id("[SEP]")).or_else(|| tokenizer.special_token_id("<|sep|>"))
        } else {
            None
        };
        if kind == Kind::Laya && (marker.is_none() || sep.is_none() || spec.max_head_tokens == 0) {
            return Err("the decision model has no mask or sep token, or no valid max_head_tokens".into());
        }
        if kind == Kind::Lfm2D1Omni && marker.is_none() {
            return Err("the decision model has no mask token".into());
        }
        let mut model = Self {
            spec: spec.clone(),
            kind,
            labels,
            max_options,
            quoted,
            option_end,
            marker,
            sep,
            switch: None,
            edge_values: 0,
            edge_groups: Vec::new(),
            edge_codes: Vec::new(),
            d1_noul_tail: String::new(),
            d1_lead: String::new(),
            laya: None,
            lfm2_head: None,
            clef_head: None,
            span_head: None,
            mapping: mapping.clone(),
        };
        // Head loaders read the mapping; the kinds that need one were rejected above when it is absent.
        if let Some(mapping) = &mapping {
            if kind.is_lfm3() {
                model.init_d1(tokenizer)?;
            }
            if kind == Kind::Laya {
                match crate::encoder_laya::LayaModel::load(mapping) {
                    Ok(m) => model.laya = Some(std::sync::Arc::new(m)),
                    Err(message) => return Err(format!("the LAYA model cannot be loaded: {message}")),
                }
            }
            if matches!(kind, Kind::Lfm2D1Omni) {
                let cfg = crate::config::ModelConfig::from_gguf(mapping)?;
                let head_layers = spec.decision_blocks;
                let backbone = cfg.layers.saturating_sub(head_layers);
                if head_layers > 0 {
                    match headblock::DecisionHead::load(mapping, backbone, head_layers, cfg.hidden, cfg.heads.max(1), cfg.kv_heads.max(1), cfg.eps) {
                        Ok(h) => model.lfm2_head = Some(h),
                        Err(message) => return Err(format!("the lfm2-d1-omni decision head cannot be loaded: {message}")),
                    }
                }
            }
            if matches!(kind, Kind::Clef | Kind::ClefOmni) {
                let cfg = crate::config::ModelConfig::from_gguf(mapping)?;
                let routing = spec.extra_decision.get("routing_block_count").copied().unwrap_or(0);
                let joint = spec.decision_blocks;
                let heads_h = spec.extra_decision.get("head_count").copied().unwrap_or(2);
                match clef::ClefHead::load(mapping, routing, joint, heads_h, cfg.eps) {
                    Ok(h) => model.clef_head = Some(h),
                    Err(message) => return Err(format!("the CLEF decision head cannot be loaded: {message}")),
                }
            }
            if kind == Kind::VllmDecision2 {
                let cfg = crate::config::ModelConfig::from_gguf(mapping)?;
                match span::SpanHead::load(mapping, cfg.hidden, cfg.eps) {
                    Ok(h) => model.span_head = Some(h),
                    Err(message) => return Err(format!("the span decision head cannot be loaded: {message}")),
                }
            }
            if kind == Kind::GraniteSwitch {
                let cfg = crate::config::ModelConfig::from_gguf(mapping)?;
                match switch::SwitchWeights::load(mapping, &spec.arch, cfg.layers, cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.ff) {
                    Ok(sw) => model.switch = Some(std::sync::Arc::new(sw)),
                    Err(message) => return Err(format!("granite-switch weights cannot be loaded: {message}")),
                }
            }
        }
        Ok(model)
    }


    /// Lexical rows of the CLEF head: the rows of the output matrix when the file has one, else
    /// the token embeddings (`output_lexical` of llama.cpp).
    pub(crate) fn token_embeddings(&self, tokens: &[u32], width: usize) -> Result<Vec<f32>, String> {
        let mapping = self.mapping.as_ref().ok_or("the model file is not available")?;
        let name = if mapping.index().tensors.iter().any(|t| t.name == "output.weight") { "output.weight" } else { "token_embd.weight" };
        let info = mapping.index().tensors.iter().find(|t| t.name == name).ok_or_else(|| format!("missing {name}"))?;
        let dims = &info.dimensions;
        let (cols, rows) = if dims.len() >= 2 {
            (dims[0] as usize, dims[1] as usize)
        } else {
            (width, dims.first().copied().unwrap_or(0) as usize / width.max(1))
        };
        if cols != width {
            return Err(format!("{name} row width {cols} does not match the head width {width}"));
        }
        let want: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        crate::compute::dequantize_rows(mapping.tensor_bytes(name)?, info.type_id, cols, rows, &want).map_err(|e| format!("{name}: {e}"))
    }

    pub(crate) fn type_name(&self) -> &str {
        &self.spec.type_name
    }

    /// The joint prompt of clef / clef-omni / vllm-decision2 (`fill_task_joint` in llama.cpp):
    /// the template is given the sorted state and questions plus the marker texts, then the pieces
    /// are split at the separator. Here the template renders with `questions` of the request in
    /// order and the canonical marker texts.
    pub(super) fn render_clef_prompt(&self, state: &Value, questions: &[Question], _tokenizer: &TokenizerBundle) -> Result<String, String> {
        let escape_marker = |text: &str| text.replace("<<clef:", "<<clef ");
        let mut inp_questions = Vec::new();
        for question in questions {
            let mut options = Vec::new();
            for (key, description) in &question.options {
                options.push(json!({"key": escape_special(key), "description": map_strings(description, &escape_special)}));
            }
            inp_questions.push(json!({
                "id": escape_special(&question.id),
                "type": question.kind.name(),
                "instructions": map_strings(&question.instructions, &escape_special),
                "options": options,
            }));
        }
        let mut context = json!({
            "state": sort_keys(state),
            "questions": inp_questions,
            "images": [],
        });
        let sorted = sort_keys(&context);
        context = map_strings(&sorted, &|t| escape_marker(t));
        context["sep"] = json!("<<clef:sep>>");
        context["mark_question"] = json!("<<clef:question>>");
        context["mark_option"] = json!("<<clef:option>>");
        let text = crate::chat_template::render(&self.spec.template, &context)?;
        Ok(text)
    }

    pub(crate) fn can_generate_text(&self) -> bool {
        self.kind.can_generate()
    }

    /// Ordinary text generation does not run the granite-switch adapters: llama.cpp substitutes
    /// the adapter tokens and switches the LoRA deltas per token in every graph, including
    /// generation. Here the plain decoder would silently ignore them, so generation with an
    /// adapter token in the prompt is refused with this reason instead.
    pub(crate) fn adapter_token_error(&self, prompt: &[i64]) -> Option<String> {
        let sw = self.switch.as_ref()?;
        for &id in prompt {
            if id >= 0 && u32::try_from(id).map(|u| sw.token_to_slot.contains_key(&u)).unwrap_or(false) {
                return Some("granite-switch adapter tokens need POST /v1/systemone; text generation does not run the adapter switching".into());
            }
        }
        None
    }

    /// Derive the lfm3-d1 prompt pieces and the box-edge grid, as llama.cpp `init` does.
    pub(super) fn init_d1(&mut self, tokenizer: &TokenizerBundle) -> Result<(), String> {
        let noul = typed::yes_no_question();
        let lone = self.render_prompt(&Value::Null, &[], &noul, 0, tokenizer)?;
        let Some(pos_lead) = lone.rfind(typed::D1_ASSISTANT) else {
            return Err("unexpected layout of the decision prompt".into());
        };
        if !lone.starts_with(typed::D1_HEAD) {
            return Err("unexpected layout of the decision prompt".into());
        }
        self.d1_noul_tail = lone[typed::D1_HEAD.len()..].to_owned();
        self.d1_lead = lone[pos_lead + typed::D1_ASSISTANT.len()..].to_owned();
        // Box edge grid: 0..999 as number tokens, else 128 codes.
        let grid = Question {
            id: String::new(),
            kind: QuestionType::Number,
            instructions: Value::Null,
            options: Vec::new(),
            multiple: false,
            low: 0.0,
            high: 0.999,
            n_values: 1000,
            unit: Value::Null,
            n_blocks: 0,
            is_typed_lfm3_codes: true,
        };
        if let Some(groups) = typed::number_groups(&grid, tokenizer, 1000.0) {
            self.edge_groups = groups;
            self.edge_values = 1000;
            self.edge_codes = Vec::new();
        } else {
            let mut g128 = grid.clone();
            g128.high = 1.0;
            g128.n_values = 128;
            if let Ok(codes) = Self::d1_labels(&typed::grid_question(&g128), tokenizer) {
                self.edge_codes = codes.iter().map(|(text, _)| text.clone()).collect();
                self.edge_groups = codes.into_iter().map(|(_, g)| g).collect();
                self.edge_values = 128;
            }
        }
        Ok(())
    }

    /// Render one prompt (no media), for the lone-noul derivation and ordinary reads.
    pub(super) fn render_prompt(&self, state: &Value, questions: &[Question], question: &Question, variant: usize, tokenizer: &TokenizerBundle) -> Result<String, String> {
        let d1 = if matches!(self.kind, Kind::Lfm2D1 | Kind::Lfm3D1 | Kind::Lfm3D1Omni) {
            Self::d1_labels(question, tokenizer)?
        } else {
            Vec::new()
        };
        let mut instructions = map_strings(&question.instructions, &escape_special);
        if self.kind.is_lfm3() && !matches!(instructions, Value::String(_)) {
            instructions = json!(typed::py_text(&instructions));
        }
        let state_value = if self.kind.is_lfm3() {
            // d1_break over every string (keys included); the state arrives prepared.
            let spellings = &self.quoted;
            let firsts: String = {
                let mut f = String::new();
                for sp in spellings.iter() {
                    if let Some(c) = sp.chars().next() {
                        if !f.contains(c) {
                            f.push(c);
                        }
                    }
                }
                f
            };
            map_strings(state, &|t| typed::d1_break(t, spellings, &firsts))
        } else {
            state.clone()
        };
        let mut context = json!({
            "id": escape_special(&question.id),
            "type": question.kind.name(),
            "instructions": instructions,
            "state": state_value,
            "options": self.render_options(question, variant == 1, &d1)?,
        });
        if self.kind.is_lfm3() {
            // Descriptions that are not text/null (except a choice without a truthy description)
            // are written with Python str(); then every string is broken at special tokens.
            if let Some(options) = context["options"].as_array_mut() {
                for opt in options.iter_mut() {
                    let desc = opt["description"].clone();
                    let keep = desc.is_string() || desc.is_null() || (question.kind == QuestionType::Choice && !is_truthy(&desc));
                    if !keep {
                        opt["description"] = json!(typed::py_text(&desc));
                    }
                }
            }
            let spellings = &self.quoted;
            let firsts: String = {
                let mut f = String::new();
                for sp in spellings.iter() {
                    if let Some(c) = sp.chars().next() {
                        if !f.contains(c) {
                            f.push(c);
                        }
                    }
                }
                f
            };
            context = map_strings(&context, &|t| typed::d1_break(t, spellings, &firsts));
        }
        if matches!(self.kind, Kind::Laya) {
            // The marker text must not appear in the input: replace with a space.
            if let Some(marker_id) = self.marker {
                if let Some(text) = token_text(tokenizer, marker_id) {
                    context = map_strings(&context, &|t| t.replace(&text, " "));
                }
            }
        }
        if matches!(self.kind, Kind::Clef | Kind::ClefOmni) {
            // The joint prompt is built by render_clef_prompt instead.
        }
        if matches!(self.kind, Kind::Clef | Kind::ClefOmni) {
            // build with render_clef_prompt
        }
        if self.kind == Kind::Nimble {
            context["questions"] = questions
                .iter()
                .map(|q| {
                    Ok(json!({
                        "id": escape_special(&q.id),
                        "type": q.kind.name(),
                        "instructions": map_strings(&q.instructions, &escape_special),
                        "options": self.render_options(q, false, &[])?,
                    }))
                })
                .collect::<Result<Value, String>>()?;
        }
        if self.kind == Kind::Lev {
            context = sort_keys(&context);
        }
        context["images"] = json!([]);
        crate::chat_template::render(&self.spec.template, &context)
    }

    pub(super) fn params(&self, body: &Value) -> Result<DecisionParams, String> {
        for key in ["score_readout", "abstain_below", "set_size"] {
            if body.get(key).is_some_and(|v| !v.is_null()) && !self.kind.is_lfm3() {
                return Err(format!("\"{key}\" is only supported by lfm3-d1 and lfm3-d1-omni"));
            }
        }
        let mut params = DecisionParams::default();
        if let Some(v) = body.get("score_readout").filter(|v| !v.is_null()) {
            let readout = v.as_str().ok_or("\"score_readout\" must be one of: mean, median, argmax")?;
            if !matches!(readout, "mean" | "median" | "argmax") {
                return Err("\"score_readout\" must be one of: mean, median, argmax".into());
            }
            params.score_readout = readout.to_owned();
        }
        if let Some(v) = body.get("abstain_below").filter(|v| !v.is_null()) {
            if !v.is_number() {
                return Err("\"abstain_below\" must be a share in (0, 1]".into());
            }
            let share = v.as_f64().filter(|x| *x > 0.0 && *x <= 1.0).ok_or("\"abstain_below\" must be a share in (0, 1]")?;
            params.abstain_below = share;
        }
        if let Some(v) = body.get("set_size").filter(|v| !v.is_null()) {
            let n = v.as_i64().filter(|_| v.is_i64() || v.is_u64()).filter(|n| *n >= 1).ok_or("\"set_size\" must be a whole number from 1")?;
            params.set_size = n as usize;
        }
        Ok(params)
    }

    pub(super) fn questions(&self, body: &Value) -> Result<Vec<Question>, String> {
        let null_state = matches!(self.kind, Kind::Lfm2D1 | Kind::Lfm2D1Omni | Kind::VllmD3 | Kind::Lfm3D1 | Kind::Lfm3D1Omni | Kind::Nemotron);
        match body.get("state") {
            Some(state) if !state.is_null() || null_state => {}
            _ => return Err("\"state\" must be provided".into()),
        }
        if self.kind == Kind::VllmDecision2 && !is_payload(&body["state"]) {
            return Err("\"state\" must be text, an object or an array".into());
        }
        if self.kind == Kind::Nemotron {
            for key in body.as_object().map(|m| m.keys().cloned().collect::<Vec<_>>()).unwrap_or_default() {
                if key == "assets" {
                    if !body["assets"].as_object().is_some_and(|o| o.is_empty()) {
                        return Err("\"assets\" must be an empty object for text decisions".into());
                    }
                    continue;
                }
                if key != "state" && key != "questions" && key != "model" {
                    return Err(format!("unsupported field for text decisions: {key}"));
                }
            }
        }
        if body.get("videos").is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty())) {
            return Err("\"videos\" is not supported".into());
        }
        for key in ["files", "images", "audio"] {
            if body.get(key).is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|a| !a.is_empty())) {
                if self.kind.is_lfm3() || matches!(self.kind, Kind::Lfm2D1Omni | Kind::Clef | Kind::ClefOmni | Kind::OpenJev | Kind::PplxDecider | Kind::VllmD3 | Kind::Lfm2D1 | Kind::H2oLightning) {
                    return Err("media input is not supported by this server yet: it answers questions about text".into());
                }
                return Err(format!("\"{key}\" is not supported yet: this server answers questions about text"));
            }
        }
        let Some(map) = body.get("questions").and_then(Value::as_object).filter(|m| !m.is_empty()) else {
            return Err("\"questions\" must be a non-empty object".into());
        };
        if map.len() > MAX_QUESTIONS && self.kind == Kind::Nemotron {
            return Err(format!("this model supports at most {MAX_QUESTIONS} questions"));
        }
        map.iter().map(|(id, q)| parse_question(self.kind, self.max_options, id, q)).collect()
    }

    /// h2o-lightning: special tokens written in the input are quoted with JSON escapes.
    pub(super) fn h2o_quote(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            match self.quoted.iter().find(|s| rest.starts_with(s.as_str())) {
                Some(hit) => {
                    out.push_str(&hit.replace('<', "\\u003c").replace('>', "\\u003e"));
                    rest = &rest[hit.len()..];
                }
                None => {
                    out.push(c);
                    rest = &rest[c.len_utf8()..];
                }
            }
        }
        out
    }

    /// Done once per request.
    pub(super) fn prepare_state(&self, state: &Value, tokenizer: &TokenizerBundle) -> Result<Value, String> {
        if self.kind == Kind::Kev {
            return Ok(Value::String(kev_text(state)?));
        }
        if self.kind != Kind::H2oLightning {
            return Ok(map_strings(state, &escape_special));
        }
        let mut text = match state {
            Value::String(s) => s.clone(),
            other => py_json(other, "separators=(',', ':')")?,
        };
        if text.len() > H2O_MAX_STATE_TOKENS {
            let ids = tokenizer.encode_without_bos(&text)?;
            if ids.len() > H2O_MAX_STATE_TOKENS {
                let half = H2O_MAX_STATE_TOKENS / 2;
                text = format!("{}\n...\n{}", tokenizer.decode(&ids[..half], false)?, tokenizer.decode(&ids[ids.len() - half..], false)?);
            }
        }
        Ok(Value::String(self.h2o_quote(&text)))
    }

    /// The labels of an lfm2-d1 question: their texts, and for each the tokens that count as this answer.
    pub(super) fn d1_labels(question: &Question, tokenizer: &TokenizerBundle) -> Result<Vec<(String, Vec<u32>)>, String> {
        let singles = |forms: &[String]| {
            let mut out: Vec<u32> = Vec::new();
            for id in forms.iter().filter_map(|f| single_token(tokenizer, f)) {
                if !out.contains(&id) {
                    out.push(id);
                }
            }
            out
        };
        if question.kind != QuestionType::Choice {
            return question
                .options
                .iter()
                .map(|(key, _)| {
                    let forms: &[&str] = match (question.kind, key.as_str()) {
                        (QuestionType::Score, key) => &[key],
                        (_, "true") => &["yes", "Yes", "YES"],
                        _ => &["no", "No", "NO"],
                    };
                    let group = singles(&forms.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>());
                    if group.is_empty() {
                        return Err(format!("decision label is not a single token: {key}"));
                    }
                    Ok((key.clone(), group))
                })
                .collect();
        }
        let letters = question.options.iter().all(|(k, _)| k.len() == 1 && k.as_bytes()[0].is_ascii_alphabetic());
        let count = question.options.len();
        let pool: Vec<String> = ('A'..='Z')
            .map(String::from)
            .chain((0..100).map(|i| format!("{i:02}")))
            .chain(('a'..='z').map(String::from))
            .chain((0..200).map(|i| format!("#{i}")))
            .chain(('A'..='Z').flat_map(|a| ('A'..='Z').map(move |b| format!("{a}{b}"))))
            .collect();
        let mut used: Vec<u32> = Vec::new();
        let mut out = Vec::with_capacity(count);
        for (i, (key, _)) in question.options.iter().enumerate() {
            let own = if letters {
                key.clone()
            } else if count <= 26 {
                pool[i].clone()
            } else if question.is_typed_lfm3_codes {
                if i < 26 {
                    String::from((b'A' + i as u8) as char)
                } else {
                    format!("{}{}", (b'A' + ((i - 26) / 26) as u8) as char, (b'A' + ((i - 26) % 26) as u8) as char)
                }
            } else {
                format!("{i:02}")
            };
            let taken = std::iter::once(&own)
                .chain(&pool)
                .find_map(|code| single_token(tokenizer, code).filter(|id| !used.contains(id)).map(|id| (code.clone(), id)))
                .ok_or_else(|| format!("no single-token label left for {count} options"))?;
            used.push(taken.1);
            let mut group = vec![taken.1];
            group.extend(singles(&[format!(" {}", taken.0)]).into_iter().filter(|id| *id != taken.1));
            out.push((taken.0, group));
        }
        Ok(out)
    }

    pub(super) fn render_options(&self, question: &Question, reversed: bool, d1: &[(String, Vec<u32>)]) -> Result<Value, String> {
        let count = question.options.len();
        if self.kind == Kind::Kev {
            return question
                .options
                .iter()
                .map(|(key, description)| {
                    let description = if description.is_null() { Value::Null } else { Value::String(kev_text(description)?) };
                    Ok(json!({"key": escape_special(key), "description": description}))
                })
                .collect();
        }
        Ok(        (0..count)
            .map(|i| {
                let (key, description) = &question.options[if reversed { count - 1 - i } else { i }];
                let mut option = json!({"key": escape_special(key), "description": map_strings(description, &escape_special)});
                match self.kind {
                    Kind::OpenJev | Kind::Kev => {}
                    Kind::Lfm2D1 | Kind::Lfm3D1 | Kind::Lfm3D1Omni => option["label"] = json!(d1[i].0),
                    Kind::Laya | Kind::Lfm2D1Omni | Kind::Clef | Kind::ClefOmni | Kind::VllmDecision2 => {}
                    _ => option["label"] = json!(self.labels[i].1),
                }
                option
            })
            .collect())
    }

    pub(super) fn h2o_context(&self, state: &Value, question: &Question) -> Result<Value, String> {
        let instructions = match &question.instructions {
            Value::String(s) => s.trim_start().to_owned(),
            other => py_json(other, "indent=1, ensure_ascii=true, separators=(',', ': ')")?,
        };
        let last = question.options.len() - 1;
        let mut options = Vec::with_capacity(last + 1);
        for (i, (key, description)) in question.options.iter().enumerate() {
            let key = self.h2o_quote(key);
            let mut text = match description {
                Value::Null if question.kind == QuestionType::Score => Some("null".to_owned()),
                Value::Null => None,
                Value::String(s) => Some(self.h2o_quote(s)),
                other => Some(self.h2o_quote(&py_json(other, "")?)),
            };
            if i == last {
                // the text that ends the turn is stripped like the Python reference does it
                let ending = text.clone().or_else(|| (question.kind == QuestionType::Choice).then(|| key.clone()));
                if let Some(ending) = ending {
                    let stripped = ending.trim_end();
                    if stripped != ending {
                        text = Some(if stripped.is_empty() { " ".into() } else { stripped.to_owned() });
                    }
                }
            }
            options.push(json!({"label": self.labels[i].1, "key": key, "description": text}));
        }
        Ok(json!({"type": question.kind.name(), "state": state, "instructions": self.h2o_quote(&instructions), "options": options}))
    }

    /// The prompts of one question (lev shows the options of a choice in both orders).
    pub(super) fn reads(&self, state: &Value, questions: &[Question], question: &Question, tokenizer: &TokenizerBundle) -> Result<Vec<Read>, String> {
        if self.kind.is_lfm3() {
            return typed::reads(self, state, questions, question, tokenizer);
        }
        let d1 = if matches!(self.kind, Kind::Lfm2D1 | Kind::Lfm3D1 | Kind::Lfm3D1Omni) { Self::d1_labels(question, tokenizer)? } else { Vec::new() };
        let orders = if self.kind == Kind::Lev && question.kind == QuestionType::Choice && question.options.len() > 1 { 2 } else { 1 };
        let mut reads = Vec::with_capacity(orders);
        for order in 0..orders {
            let mut context = if self.kind == Kind::H2oLightning {
                self.h2o_context(state, question)?
            } else {
                json!({
                    "id": escape_special(&question.id),
                    "type": question.kind.name(),
                    "instructions": if self.kind == Kind::Kev { Value::String(kev_text(&question.instructions)?) } else { map_strings(&question.instructions, &escape_special) },
                    "state": state,
                    "options": self.render_options(question, order == 1, &d1)?,
                })
            };
            if self.kind == Kind::Nimble {
                context["questions"] = questions
                    .iter()
                    .map(|q| {
                        Ok(json!({
                            "id": escape_special(&q.id),
                            "type": q.kind.name(),
                            "instructions": map_strings(&q.instructions, &escape_special),
                            "options": self.render_options(q, false, &[])?,
                        }))
                    })
                    .collect::<Result<Value, String>>()?;
            }
            if self.kind == Kind::Lev {
                context = sort_keys(&context);
            }
            if self.kind == Kind::Lfm2D1Omni {
                // llama.cpp `render` for this kind: the template receives the d1omni
                // piece markers and the input is escaped of special spellings and of
                // the marker prefix itself.
                context = map_strings(&context, &|t| escape_special(&t.replace("<<d1omni:", "<<d1omni ")));
                context["audio"] = json!(false);
                context["sep"] = json!("<<d1omni:sep>>");
                context["mark_state"] = json!("<<d1omni:state>>");
                context["mark_question"] = json!("<<d1omni:question>>");
                context["mark_option"] = json!("<<d1omni:option>>");
            }
            context["images"] = json!([]);
            let prompt = crate::chat_template::render(&self.spec.template, &context)?;
            let prompt: Vec<i64> = if self.kind == Kind::Lfm2D1Omni {
                // llama.cpp `fill_task_d1omni`: split at the separator, tokenise each
                // piece with its budget, then join head + state + tail.
                self.d1omni_tokens(&prompt, question.options.len(), tokenizer)?
            } else {
                tokenizer.encode_without_bos(&prompt)?.into_iter().map(i64::from).collect()
            };
            let options: Vec<usize> = match self.option_end {
                Some(end) => prompt.iter().enumerate().filter(|(_, id)| **id == i64::from(end)).map(|(i, _)| i).collect(),
                None => Vec::new(),
            };
            if self.option_end.is_some() && options.len() != question.options.len() {
                return Err("unexpected layout of the decision prompt".into());
            }
            let groups = match self.kind {
                Kind::Kev | Kind::Lfm2D1Omni => Vec::new(),
                Kind::Lfm2D1 | Kind::Lfm3D1 | Kind::Lfm3D1Omni => d1.iter().map(|(_, group)| group.clone()).collect(),
                _ => self.labels[..self.outputs(question)].iter().map(|(id, _)| vec![*id]).collect(),
            };
            reads.push(Read { prompt, groups, options });
        }
        Ok(reads)
    }

    /// llama.cpp `fill_task_d1omni` (text only): split the rendered prompt at the
    /// separator, tokenise each piece with its budget, join head + state + tail,
    /// truncate the state to the room and the whole prompt to the token limit.
    pub(super) fn d1omni_tokens(&self, prompt: &str, n_options: usize, tokenizer: &TokenizerBundle) -> Result<Vec<i64>, String> {
        const SEP: &str = "<<d1omni:sep>>";
        const MARK_STATE: &str = "<<d1omni:state>>";
        const MARK_QUESTION: &str = "<<d1omni:question>>";
        const MARK_OPTION: &str = "<<d1omni:option>>";
        const MAX_TOKENS: usize = 16384;
        let invalid = || "unexpected layout of the decision prompt".to_string();
        let pieces: Vec<&str> = prompt.split(SEP).collect();
        if pieces.is_empty() || !pieces[0].is_empty() {
            return Err(invalid());
        }
        let n_options_i = n_options.max(1);
        let n_budget = (24 * n_options_i + 32).clamp(96, MAX_TOKENS / 2);
        let n_option_max = ((n_budget.saturating_sub(3 * n_options_i)) / n_options_i).max(2);
        let n_question_max = n_budget.max(16);
        let mut head: Vec<i64> = Vec::new();
        let mut body: Vec<i64> = Vec::new();
        let mut tail: Vec<i64> = Vec::new();
        let mut has_state = false;
        for piece in &pieces[1..] {
            let (text, budget, is_state) = if let Some(t) = piece.strip_prefix(MARK_STATE) {
                (t, None, true)
            } else if let Some(t) = piece.strip_prefix(MARK_QUESTION) {
                (t, Some(n_question_max), false)
            } else if let Some(t) = piece.strip_prefix(MARK_OPTION) {
                (t, Some(n_option_max), false)
            } else {
                (*piece, None, false)
            };
            let mut toks: Vec<i64> = tokenizer.encode_without_bos(text)?.into_iter().map(i64::from).collect();
            if let Some(b) = budget {
                toks.truncate(b);
            }
            if is_state {
                if has_state {
                    return Err(invalid());
                }
                body = toks;
                has_state = true;
            } else if has_state {
                tail.extend(toks);
            } else {
                head.extend(toks);
            }
        }
        if !has_state {
            return Err(invalid());
        }
        let n_max = MAX_TOKENS;
        let room = n_max.saturating_sub((head.len() + tail.len()).min(n_max));
        body.truncate(room);
        let mut out = head;
        out.extend(body);
        out.extend(tail);
        out.truncate(n_max);
        Ok(out)
    }

    pub(super) fn outputs(&self, question: &Question) -> usize {
        if self.kind == Kind::Lev && question.kind == QuestionType::Noul {
            return LEV_RATINGS;
        }
        if question.multiple {
            return 2 * question.options.len();
        }
        match question.kind {
            QuestionType::Number => question.n_values,
            QuestionType::Box => 2 + 4 * self.d1_edge_values(question),
            QuestionType::Boxes => question.n_blocks * (2 + 4 * self.d1_edge_values(question)),
            _ => question.options.len(),
        }
    }

    /// Number of values of the box-edge grid (1000 for number tokens, else 128 codes).
    fn d1_edge_values(&self, _question: &Question) -> usize {
        self.edge_values
    }

    pub(super) fn temperature(&self, question: &Question) -> f64 {
        let n = question.options.len();
        let bucket = match (self.kind, n) {
            (Kind::Lev, 0..=8) => "small",
            (Kind::Lev, 9..=26) => "mid",
            (Kind::Lev, _) => "large",
            (_, 0..=2) => "2",
            (_, 3..=5) => "3_5",
            (_, 6..=10) => "6_10",
            _ => "11",
        };
        let name = question.kind.name();
        let find = |key: &str| self.spec.temperatures.get(key).copied();
        find(&format!("{name}.{bucket}")).or_else(|| find(name)).unwrap_or(1.0)
    }

    /// The answer from the scores of each prompt of the question.
    pub(super) fn answer(&self, question: &Question, scores: &[Vec<f64>]) -> Result<Value, String> {
        self.answer_inner(question, scores, &DecisionParams::default())
    }

    pub(super) fn answer_inner(&self, question: &Question, scores: &[Vec<f64>], params: &DecisionParams) -> Result<Value, String> {
        if question.is_typed() {
            return typed::format_typed(self, question, &scores[0]);
        }
        let n = self.outputs(question);
        let temperature = self.temperature(question);
        let mut probs = vec![0.0f64; n];
        for (order, scores_of_order) in scores.iter().enumerate() {
            if scores_of_order.len() != n || scores_of_order.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
                return Err("the model could not evaluate the decision".into());
            }
            let mut logits = scores_of_order.clone();
            if let Some(bias) = self.spec.score_bias.get(&n).filter(|_| question.kind == QuestionType::Score) {
                logits.iter_mut().zip(bias).for_each(|(l, b)| *l += b);
            }
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = logits.iter().map(|l| ((l - max) / temperature).exp()).collect();
            let sum: f64 = p.iter().sum();
            for (i, p) in p.iter().enumerate() {
                // the second prompt lists the options in the reverse order
                probs[if order == 0 { i } else { n - 1 - i }] += p / sum / scores.len() as f64;
            }
        }
        if question.kind == QuestionType::Noul {
            let yes = if self.kind == Kind::Lev {
                probs.iter().enumerate().map(|(i, p)| p * i as f64 / (n - 1) as f64).sum()
            } else {
                question.options.iter().position(|(key, _)| key == "true").map_or(0.0, |i| probs[i])
            };
            return Ok(json!({"type": "noul", "noul": yes}));
        }
        let best = (0..n).fold(0, |best, i| if probs[i] > probs[best] { i } else { best });
        let probabilities: Map<String, Value> = question.options.iter().zip(&probs).map(|((key, _), p)| (key.clone(), json!(p))).collect();
        let confidence = |kind: QuestionType| -> f64 {
            if self.kind.entropy_confidence() {
                entropy_confidence(&probs)
            } else if self.kind.is_lfm3() {
                probs.iter().copied().fold(0.0, f64::max)
            } else if kind == QuestionType::Score {
                score_confidence(&probs)
            } else {
                choice_confidence(&probs)
            }
        };
        if question.kind == QuestionType::Choice {
            let mut best = best;
            let mut conf = confidence(QuestionType::Choice);
            if self.kind.is_lfm3() && params.abstain_below > 0.0 {
                if let Some(abstain) = typed::abstain_option(question) {
                    let mut total = 0.0;
                    let mut p_max: f64 = 0.0;
                    for (i, p) in probs.iter().enumerate() {
                        if i != abstain {
                            total += p;
                            p_max = p_max.max(*p);
                        }
                    }
                    if total <= 0.0 || p_max < params.abstain_below * total {
                        best = abstain;
                    }
                    conf = probs[best];
                }
            }
            return Ok(json!({
                "type": "choice",
                "choice": question.options[best].0,
                "probabilities": probabilities,
                "confidence": conf,
            }));
        }
        let mut legend: Map<String, Value> = Map::new();
        for (key, description) in &question.options {
            let value = if self.kind.canonical_legend() && !description.is_string() {
                json!(serde_json::to_string(&sort_keys(description)).map_err(|e| e.to_string())?)
            } else {
                description.clone()
            };
            legend.insert(key.clone(), value);
        }
        let mut expected: f64 = probs.iter().enumerate().map(|(i, p)| i as f64 * p).sum();
        if self.kind.is_lfm3() {
            match params.score_readout.as_str() {
                "median" => {
                    let mut mass = 0.0;
                    let mut level = probs.len().saturating_sub(1);
                    for (i, p) in probs.iter().enumerate() {
                        if mass >= 0.5 {
                            break;
                        }
                        mass += p;
                        level = i;
                    }
                    expected = level as f64;
                }
                "argmax" => {
                    expected = best as f64;
                }
                _ => {}
            }
        }
        Ok(json!({
            "type": "score",
            "score": expected,
            "legend": legend,
            "probabilities": probabilities,
            "confidence": confidence(QuestionType::Score),
        }))
    }
}
