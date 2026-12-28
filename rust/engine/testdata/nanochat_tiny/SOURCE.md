## Source

Tiny nanochat checkpoint (random weights, seed 1234) generated with
`scripts/hf_golden.py` from the transformers `NanoChatConfig` class;
`reference.json` holds recorded last-row logits (transformers, F32). The
authors' newer gpt.py-family variant (smear, backout, per-layer lambdas, value
embeddings) is covered by generated checkpoints in the crate tests
(`nanochat_variant_specs` in `hybrid_tests.rs`), built from the tensor layout
of the released Nekochu/nanochat-d24 files. No code of the authors is copied
into this repository.
