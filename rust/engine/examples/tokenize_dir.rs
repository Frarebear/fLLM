//! Print token ids for JSON-encoded lines of stdin using a checkpoint directory's tokenizer:
//! `tokenize_dir CHECKPOINT_DIR < lines.jsonl` (the same conversion the native loader applies).
use fllm_engine::tokenizer::TokenizerBundle;
use std::io::BufRead;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("checkpoint directory is required")?;
    let path = std::path::Path::new(&dir);
    let text = match std::fs::read_to_string(path.join("tokenizer.json")) {
        Ok(text) => text,
        Err(_) => fllm_checkpoint::tokenizer_json_from_dir(path)?,
    };
    let tokenizer = TokenizerBundle::from_hf_json_bytes(text.as_bytes()).ok_or("invalid tokenizer.json")?;
    for line in std::io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line?)?;
        println!("{}", serde_json::to_string(&tokenizer.encode_without_bos(&text)?)?);
    }
    Ok(())
}
