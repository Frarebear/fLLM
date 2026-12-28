#!/usr/bin/env python3
"""Regenerate the tiny classic-family fixtures under rust/engine/testdata/classic/.

Run with the hf venv:

    python3 scripts/hf_golden.py classic <outdir> --authors <dir>

`<dir>` holds the authors' code packages used for the shapes transformers
does not implement (`mosaicgpt/`, `replit15/`, `bitnet/` subfolders; the
replit-code-v1.5-3b and mpt-1b-redpajama-200b and bitnet_b1_58-large
repositories carry them). Without `--authors` those three fixtures are
skipped with a note.

Each family gets a scaled-down random checkpoint written by its reference
implementation (transformers, or the authors' code where the reference
class does not implement the released shape), with random norm weights
and biases (not 1/0), and recorded last-row logits for prompt lengths
1, 2, 4, 12 and 40 from the reloaded checkpoint. Weights are multiplied
by 3 after init so the logits span a wide range and small errors show.
"""
import argparse
import json
import pathlib
import sys

import torch

HIDDEN, LAYERS, VOCAB, HEADS = 48, 2, 320, 6
LENGTHS = (1, 2, 4, 12, 40)


def scale3(model):
    g = torch.Generator().manual_seed(31337)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "norm" in n and p.dim() == 1 and n.endswith(".weight"):
                p.copy_(1.0 + 0.4 * torch.randn(p.shape, generator=g))
            elif "norm" in n and n.endswith(".bias"):
                p.copy_(0.3 * torch.randn(p.shape, generator=g))
            elif p.dim() >= 2:
                p.mul_(3.0)
            elif n.endswith(".bias"):
                p.mul_(3.0)
    return model


def record(out, name, model, save=None, reload_model=True):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    if save is None:
        model.save_pretrained(d, safe_serialization=True)
    else:
        save(d, model)
    if reload_model:
        # Record from the reloaded checkpoint: a tied checkpoint can save a
        # different effective model than the in-memory one (OPT ties its head).
        from transformers import AutoModelForCausalLM
        try:
            model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager")
        except Exception:
            pass  # authors' classes that AutoModel does not know keep the in-memory model
    model.eval()
    g = torch.Generator().manual_seed(777)
    cases = {}
    for ln in LENGTHS:
        ids = torch.randint(4, VOCAB, (1, ln), generator=g)
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0, -1].float()
        cases[f"len{ln}"] = {"ids": ids[0].tolist(), "logits": logits.tolist()}
    (d / "golden.json").write_text(json.dumps({"cases": cases}))
    print(name, "done")


def main_fixtures(out):
    from transformers import (GPTNeoConfig, GPTNeoForCausalLM, GPTJConfig, GPTJForCausalLM,
                              OPTConfig, OPTForCausalLM, MptConfig, MptForCausalLM,
                              PersimmonConfig, PersimmonForCausalLM)
    torch.manual_seed(4242)
    record(out, "gpt_neo", scale3(GPTNeoForCausalLM(GPTNeoConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, num_layers=LAYERS, num_heads=HEADS,
        max_position_embeddings=256, intermediate_size=96, window_size=4,
        attention_types=[[["global", "local"], 1]]))))
    record(out, "gptj", scale3(GPTJForCausalLM(GPTJConfig(
        vocab_size=VOCAB, n_embd=HIDDEN, n_layer=LAYERS, n_head=HEADS, n_positions=256,
        n_inner=96, rotary_dim=8))))
    record(out, "opt", scale3(OPTForCausalLM(OPTConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
        ffn_dim=96, max_position_embeddings=256, bos_token_id=1, eos_token_id=2, pad_token_id=3))))
    record(out, "opt_postnorm", scale3(OPTForCausalLM(OPTConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
        ffn_dim=96, max_position_embeddings=256, word_embed_proj_dim=24,
        do_layer_norm_before=False, bos_token_id=1, eos_token_id=2, pad_token_id=3,
        tie_word_embeddings=False, activation_function="relu"))))
    record(out, "opt_gelu", scale3(OPTForCausalLM(OPTConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
        ffn_dim=96, max_position_embeddings=256, word_embed_proj_dim=48,
        do_layer_norm_before=True, bos_token_id=1, eos_token_id=2, pad_token_id=3,
        tie_word_embeddings=False, activation_function="gelu"))))
    record(out, "mpt", scale3(MptForCausalLM(MptConfig(
        d_model=HIDDEN, n_heads=HEADS, n_layers=LAYERS, vocab_size=VOCAB, max_seq_len=256,
        expansion_ratio=2, attn_config={"alibi": True, "alibi_bias_max": 8, "clip_qkv": 2.5}))))
    record(out, "persimmon", scale3(PersimmonForCausalLM(PersimmonConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS, num_attention_heads=HEADS,
        intermediate_size=96, max_position_embeddings=256))))
    try:
        import transformers
        record(out, "diffllama", scale3(transformers.DiffLlamaForCausalLM(transformers.DiffLlamaConfig(
            vocab_size=VOCAB, hidden_size=HIDDEN, num_hidden_layers=LAYERS,
            num_attention_heads=HEADS, num_key_value_heads=2, intermediate_size=96,
            max_position_embeddings=256))))
    except Exception as e:
        print("diffllama skipped:", e)


def authors_fixtures(out, authors):
    sys.path.insert(0, str(authors))
    import importlib
    from safetensors.torch import save_file

    # MosaicGPT (authors' code): flat config keys, ln_1/ln_2, q_ln/k_ln.
    from mosaicgpt.configuration_mosaic_gpt import MosaicGPTConfig
    from mosaicgpt.mosaic_gpt import MosaicGPT
    for name, qk_ln in (("mosaicgpt", False), ("mosaicgpt_qkln", True)):
        cfg = MosaicGPTConfig(d_model=HIDDEN, n_heads=HEADS, n_layers=LAYERS, mlp_ratio=2,
                              max_seq_len=256, vocab_size=VOCAB, attn_pdrop=0, resid_pdrop=0,
                              emb_pdrop=0, attn_impl="torch", attn_qk_ln=qk_ln,
                              attn_clip_qkv=2.5, alibi=True, alibi_bias_max=6,
                              no_bias=False, low_precision_layernorm=False, use_cache=False)
        torch.manual_seed(4242)
        record(out, name, scale3(MosaicGPT(cfg)))

    # Replit grouped-query MPT (authors' code, kv_n_heads 3 of 6 heads).
    cfgmod = importlib.import_module("replit15.configuration_mpt")
    mod = importlib.import_module("replit15.modeling_mpt")
    rcfg = cfgmod.MPTConfig(
        d_model=HIDDEN, n_heads=HEADS, n_layers=LAYERS, vocab_size=VOCAB, max_seq_len=256,
        expansion_ratio=2,
        attn_config={"alibi": True, "alibi_bias_max": 6, "clip_qkv": 2.5, "kv_n_heads": 3,
                     "attn_type": "grouped_query_attention", "attn_impl": "torch"},
        norm_type="layernorm", no_bias=False, learned_pos_emb=False)
    rcfg.tie_word_embeddings = True
    torch.manual_seed(4243)
    record(out, "mpt_grouped", scale3(mod.MPTForCausalLM(rcfg)))

    # BitNet original checkpoints (1bitLLM authors' code, original names).
    from transformers.cache_utils import DynamicCache
    if not hasattr(DynamicCache, "from_legacy_cache"):
        DynamicCache.from_legacy_cache = staticmethod(lambda past=None: DynamicCache())
    bcfgmod = importlib.import_module("bitnet.configuration_bitnet")
    bmod = importlib.import_module("bitnet.modeling_bitnet")
    bcfg = bcfgmod.BitnetConfig(vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=96,
                                num_hidden_layers=LAYERS, num_attention_heads=HEADS,
                                num_key_value_heads=2, max_position_embeddings=256,
                                rms_norm_eps=1e-5, tie_word_embeddings=False,
                                hidden_act="relu2", weight_bits=1, input_bits=8, rope_theta=10000.0)
    bcfg.rope_scaling = None
    bcfg._attn_implementation = "eager"  # the sdpa class computes differently; record the eager math
    torch.manual_seed(4244)
    bm = scale3(bmod.BitnetForCausalLM(bcfg)); bm.eval()

    def save_bitnet(d, model):
        save_file({k: v.detach().contiguous() for k, v in model.state_dict().items()},
                  str(d / "model.safetensors"), metadata={"format": "pt"})
        cfgdict = bcfg.to_dict()
        cfgdict.pop("rope_scaling", None)
        cfgdict["architectures"] = ["BitnetForCausalLM"]
        (d / "config.json").write_text(json.dumps(cfgdict, indent=2))

    # No AutoModel reload here: the saved config's model_type is "llama", so
    # AutoModel would load it as LlamaForCausalLM and record wrong logits.
    record(out, "bitnet_orig", bm, save=save_bitnet, reload_model=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("outdir")
    ap.add_argument("--authors", type=pathlib.Path, default=None,
                    help="folder holding the authors' code packages (mosaicgpt/, replit15/, bitnet/)")
    args = ap.parse_args()
    out = pathlib.Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    main_fixtures(out)
    if args.authors is not None:
        authors_fixtures(out, args.authors)
    else:
        print("authors fixtures skipped (pass --authors <dir>)")


if __name__ == "__main__":
    main()
