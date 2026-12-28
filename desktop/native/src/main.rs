fn main() -> iced::Result {
    if fllm_app::run_limited_helper() {
        return Ok(());
    }
    fllm_app::run()
}
// (touched for the helper build)
// (touch)
