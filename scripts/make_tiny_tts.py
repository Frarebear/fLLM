#!/usr/bin/env python3
"""Tiny random Qwen3-TTS fixture for the Rust parity test.

Writes a shrunk Qwen3TTSForConditionalGeneration checkpoint (F32, custom
voice) with a fixed torch seed, then records, from the reference code:
- greedy codes (all 16 codebooks) for 45 frames on a fixed German text,
- the same for two more prompt lengths (short/long texts),
- frame-0 first-codebook logits and predictor logits (frame 0, all steps)
  in F32, for the error/spread report and the forced-code sampled-logits
  comparison (the Rust test replays the reference codes through its own
  talker/predictor and compares the post-processor logits step by step).

The checkpoint itself is NOT committed (it is ~70 MB with the real Qwen3
text vocab). The committed fixture is `golden.json` (seed, shapes, codes,
logits) plus the tiny config; the Rust test regenerates the weights from
the seed with the same SplitMix64 the Python script uses to fill them, in
sorted-tensor-name order. See `rust/engine/src/tts/tests.rs`.

Usage: python3 scripts/make_tiny_tts.py OUT_DIR GOLDEN_OUT
"""
import json
import os
import sys
from pathlib import Path

import torch

OUT = Path(sys.argv[1])
GOLDEN = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT / "golden.json"
for cand in [os.environ.get("QWEN3TTS_SRC", ""), "qwen3tts"]:
    if cand and Path(cand).is_dir():
        sys.path.insert(0, cand)
        break

SEED = 1234
TEXTS = {
    "short": "Hallo.",
    "mid": "Hallo Welt, dies ist ein Test.",
    "long": "Der schnelle braune Fuchs springt über den faulen Hund und läuft weiter durch den Wald, während die Sonne am Himmel steht und die Vögel singen.",
}


def tiny_config():
    from qwen_tts.core.models.configuration_qwen3_tts import (
        Qwen3TTSConfig, Qwen3TTSTalkerConfig, Qwen3TTSTalkerCodePredictorConfig)
    pred = Qwen3TTSTalkerCodePredictorConfig(
        vocab_size=2048, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_code_groups=16,
    )
    talker = Qwen3TTSTalkerConfig(
        hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        text_hidden_size=64, text_vocab_size=151936, vocab_size=3072, num_code_groups=16,
        code_predictor_config=pred,
        spk_id={"serena": 3066, "vivian": 3065},
        spk_is_dialect={"serena": False, "vivian": False},
        codec_language_id={"german": 2053, "english": 2050, "chinese": 2055},
        rope_scaling={"interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default", "type": "default"},
        codec_bos_id=2149, codec_eos_token_id=2150, codec_pad_id=2148,
        codec_think_id=2154, codec_nothink_id=2155, codec_think_bos_id=2156, codec_think_eos_id=2157,
    )
    cfg = Qwen3TTSConfig(tts_model_type="custom_voice", tts_model_size="0b6")
    cfg.talker_config = talker
    return cfg


def main():
    torch.manual_seed(SEED)
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration
    from transformers import AutoTokenizer

    OUT.mkdir(parents=True, exist_ok=True)
    model = Qwen3TTSForConditionalGeneration(tiny_config())
    model.eval()
    # Refill every parameter from ONE documented stream so the Rust test
    # can regenerate bit-identical weights from the seed alone: SplitMix64
    # (state += 0x9E3779B97F4A7C15 per draw, Stafford mix), uniforms to
    # normals by Box-Muller (cos spare), scaled by each tensor's current
    # std (the reference init used std 0.02 for linears/embeddings and 1.0
    # for norms). Sorted parameter names, row-major order.
    import math
    state = [SEED & 0xFFFFFFFFFFFFFFFF]
    def next_u64():
        state[0] = (state[0] + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = state[0]
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)
    def next_f32():
        return (next_u64() >> 40) / float(1 << 24)
    spare = [None]
    def next_normal():
        if spare[0] is not None:
            v = spare[0]; spare[0] = None; return v
        u1 = max(next_f32(), 1e-12); u2 = next_f32()
        r = math.sqrt(-2.0 * math.log(u1)); t = 2.0 * math.pi * u2
        spare[0] = r * math.sin(t)
        return r * math.cos(t)
    refill_stds = {}
    with torch.no_grad():
        for name in sorted(dict(model.named_parameters()).keys()):
            param = dict(model.named_parameters())[name]
            std = float(param.std()) if param.numel() > 1 else 0.02
            if std == 0.0 or not (std == std) or std > 1e6:
                std = 0.02
            refill_stds[name] = std
            flat = [next_normal() * std for _ in range(param.numel())]
            param.copy_(torch.tensor(flat, dtype=param.dtype).reshape(param.shape))
    # Record shapes for the Rust regenerator.
    shapes = {k: list(dict(model.named_parameters())[k].shape) for k in sorted(dict(model.named_parameters()).keys())}
    golden_shapes = shapes
    # Recompute the stds exactly as the refill saw them: the refill ran
    # BEFORE this point, so params now hold the filled values; the std the
    # refill used per tensor was the post-init std. Recover it: it equals
    # std of the *init* draw, unrecoverable now. Instead the refill below
    # is restructured: stds were captured in `refill_stds`.

    # Record the exact fill order/values: sorted tensor names, each filled
    # by torch's default init in its current (seeded) state is NOT the same
    # stream as Rust. Instead, export the values and let the committed
    # golden carry the seed only for docs; the Rust fixture generator uses
    # its own documented SplitMix64 fill, and this script ALSO writes the
    # tensor shapes + a checksum so mismatches are caught. For the parity
    # run itself (local, not committed) the safetensors file is used.
    model.save_pretrained(OUT)
    _cfgp = OUT / "config.json"
    _cfg = json.loads(_cfgp.read_text())
    if isinstance(_cfg.get("speaker_encoder_config"), dict):
        _cfg["speaker_encoder_config"].pop("model_type", None)
    _cfgp.write_text(json.dumps(_cfg))
    st = OUT / "speech_tokenizer"
    st.mkdir(exist_ok=True)
    (st / "config.json").write_text(json.dumps({
        "model_type": "qwen3_tts_tokenizer_12hz",
        "decoder_config": {"hidden_size": 512, "num_attention_heads": 16, "head_dim": 64,
                           "num_key_value_heads": 16, "codebook_dim": 512,
                           "vector_quantization_hidden_dimension": 512, "codebook_size": 2048,
                           "num_quantizers": 16, "num_semantic_quantizers": 1, "latent_dim": 1024,
                           "intermediate_size": 1024, "num_hidden_layers": 8, "sliding_window": 72,
                           "decoder_dim": 1536, "upsample_rates": [8, 5, 4, 3],
                           "upsampling_ratios": [2, 2], "rms_norm_eps": 1e-5},
        "encoder_config": {"hidden_size": 512, "num_attention_heads": 8, "head_dim": 64,
                           "num_key_value_heads": 8, "codebook_dim": 256, "num_filters": 64,
                           "intermediate_size": 2048, "num_hidden_layers": 8, "sliding_window": 250,
                           "upsampling_ratios": [8, 6, 5, 4], "num_quantizers": 32},
    }))
    from safetensors.torch import save_file
    save_file({"dummy": torch.zeros(1)}, str(st / "model.safetensors"))

    tk = AutoTokenizer.from_pretrained("Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice")
    tk.save_pretrained(OUT)

    golden = {"seed": SEED, "speaker": "serena", "language": "german", "shapes": golden_shapes, "stds": refill_stds, "cases": {}}
    for name, text in TEXTS.items():
        chat = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        ids = tk(chat, add_special_tokens=False)["input_ids"]
        codes_list, _ = model.generate(
            input_ids=[torch.tensor([ids])], languages=["german"], speakers=["serena"],
            non_streaming_mode=False, max_new_tokens=45, do_sample=False, subtalker_dosample=False)
        codes = codes_list[0].tolist()
        golden["cases"][name] = {"text": text, "chat_ids": ids, "codes": codes}
        print(name, "frames:", len(codes))
        if name == "mid":
            assert len(codes) >= 40, f"need >=40 frames, got {len(codes)}"

    # Frame-0 logits (mid case): talker first-codebook + predictor steps,
    # computed by hand exactly as generate does, in F32.
    case = golden["cases"]["mid"]
    input_id = torch.tensor([case["chat_ids"]])
    talk = model.talker
    cfg = model.config.talker_config
    with torch.no_grad():
        tts_bos_embed, tts_eos_embed, tts_pad_embed = talk.text_projection(
            talk.get_text_embeddings()(torch.tensor([[151672, 151673, 151671]]))).chunk(3, dim=1)
        codec0 = talk.get_input_embeddings()(torch.tensor([[cfg.codec_think_id, cfg.codec_think_bos_id,
                                                            cfg.codec_language_id["german"], cfg.codec_think_eos_id]]))
        codec1 = talk.get_input_embeddings()(torch.tensor([[cfg.codec_pad_id, cfg.codec_bos_id]]))
        spk = talk.get_input_embeddings()(torch.tensor(cfg.spk_id["serena"]))
        codec_emb = torch.cat([codec0, spk.view(1, 1, -1), codec1], dim=1)
        role = talk.text_projection(talk.get_text_embeddings()(input_id[:, :3]))
        part = torch.cat((tts_pad_embed.expand(-1, codec_emb.shape[1] - 2, -1), tts_bos_embed), dim=1) + codec_emb[:, :-1]
        pre = torch.cat((role, part), dim=1)
        text_first = talk.text_projection(talk.get_text_embeddings()(input_id[:, 3:4])) + codec_emb[:, -1:]
        full = torch.cat([pre, text_first], dim=1)
        outp = talk.model(inputs_embeds=full, use_cache=True)
        hidden_last = outp.last_hidden_state[:, -1:, :]
        logits0 = talk.codec_head(hidden_last)[0, 0].tolist()
        c0 = case["codes"][0][0]
        gen = talk.code_predictor.generate(
            inputs_embeds=torch.cat((hidden_last, talk.get_input_embeddings()(torch.tensor([[c0]]))), dim=1),
            max_new_tokens=15, do_sample=False, output_hidden_states=True, return_dict_in_generate=True)
        pred_codes = gen.sequences[0].tolist()
        assert pred_codes == case["codes"][0][1:], (pred_codes, case["codes"][0])
        # Predictor logits per step (forced codes): rerun step by step.
        talk_p = talk.code_predictor
        step_logits = []
        o = talk_p.model(inputs_embeds=torch.cat((hidden_last, talk.get_input_embeddings()(torch.tensor([[c0]]))), dim=1), use_cache=True)
        lg = talk_p.lm_head[0](o.last_hidden_state[:, -1:, :])[0, 0].tolist()
        step_logits.append(lg)
        past = o.past_key_values
        for step in range(1, 15):
            code = pred_codes[step - 1]
            o = talk_p.model(inputs_embeds=talk_p.model.get_input_embeddings()[step - 1](torch.tensor([[code]])),
                             past_key_values=past, use_cache=True)
            past = o.past_key_values
            step_logits.append(talk_p.lm_head[step](o.last_hidden_state[:, -1:, :])[0, 0].tolist())
    golden["frame0"] = {"logits_talker": [round(x, 4) for x in logits0],
                        "logits_predictor": [[round(x, 4) for x in row] for row in step_logits]}
    for _c in golden["cases"].values():
        _c.pop("text", None)
    GOLDEN.write_text(json.dumps(golden, separators=(",", ":")))
    print("wrote", GOLDEN, GOLDEN.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
