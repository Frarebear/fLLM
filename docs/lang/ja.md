# fLLM — 日本語

fLLM は Rust で書かれた言語モデル推論エンジンで、デスクトップアプリ（チャット、モデル管理）と
Web スタジオを備えています。モデルを**公開されたそのまま**実行します：GGUF ファイルと
Hugging Face のチェックポイント（safetensors または PyTorch）は変換手順なしで直接読み込まれ、
量子化された重みは**量子化されたまま**です。AWQ と GPTQ の 4 ビット、FP8、NVFP4、MXFP4、
bitsandbytes の NF4/FP4/Int8、MLX-Affine、EXL2 と EXL3 はパックされた形式のままネイティブ
カーネルで計算されます。OpenAI、Anthropic、Ollama、SGLang、TGI、llama.cpp 形式の HTTP API を
1 つのポートから提供します。バックエンドは CPU（AVX2、AVX-512、NEON）、CUDA、ネイティブ
Vulkan、Metal、ROCm/HIP、OpenGL、wgpu です。バイナリに Python は不要です。

fLLM はまだ若いプロダクトです。どのハードウェアで実際に何が動いたかは
[ステータス](../../README.md#status) を読んでください。

デスクトップアプリと Web スタジオのインターフェースは 10 言語（英語、ドイツ語、フランス語、
スペイン語、ポルトガル語、ロシア語、中国語（簡体字）、日本語、韓国語、ヘブライ語）に対応して
います。初回起動時はシステムの言語に従い、何かをダウンロードする前に言語選択画面を表示します。
インターフェースの言語がモデルに渡る内容を変えることは決してありません。
[docs/user/localization.md](../user/localization.md) を参照してください。

## クイックスタート

**1. デスクトップアプリ**（Windows、Linux、Apple Silicon の macOS）：
[最新のリリース](https://github.com/Marco-Lu2508/fLLM/releases) から `fllm-desktop-<システム>` の
アーカイブ（NVIDIA/AMD GPU 用は `-cuda` または `-rocm`/`-hip` 付き）をダウンロードし、展開して
`fllm-app` を起動します。Web ビューではないネイティブプログラムで、エンジンが同梱されています。
初回起動時にはハードウェアを表示し、メモリに収まるモデルを提案します。1 つ選べばチャットを
始められます。ターミナルは不要です。アプリはシステム証明書で署名されていないため、Windows で
警告が表示される場合があります。

**2. リリースバイナリ**（コマンドライン；Linux x86_64/aarch64、macOS aarch64/x86_64、Windows x86_64）：

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker**（イメージは ghcr.io：`latest` は CPU 用、`cuda` は NVIDIA 用）：

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. ソースからビルド**（安定版 Rust、C コンパイラ、Git。CUDA ビルドにはさらに CUDA Toolkit が必要です）：

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test` で Rust テストを実行します。Windows については [docs/windows.md](../windows.md) を参照してください。

## できること

`serve` と `run` は **GGUF** ファイルを直接読み込みます。**チェックポイント**（safetensors または
PyTorch）も手作業の手順は不要です：ローカルフォルダ、ファイル、または safetensors/PyTorch の
重みを持つ Hugging Face リポジトリは、GGUF ファイルを書かずにメモリ上の GGUF テンソルレイアウトへ
直接読み込まれ、量子化された重みはパックされた形式を保ちます。キャッシュは `FLLM_CACHE`、なければ
`$HF_HOME/hub` で、`fllm-rs list` と `fllm-rs rm owner/repo` が管理します。

形式、アーキテクチャ、API、量子化、ハードウェアの完全な表は英語版
[README](../../README.md) とリンク先のページにあります。このページは同じ内容を短くまとめ、同じ
出典へリンクしています。ページとプログラムが食い違う場合は、コードと `--help` が優先します。

## ステータス

fLLM はまだ若いプロダクトです。ハードウェアと形式ごとの状態は英語版の
[ステータス](../../README.md#status) を読んでください。

## 測定値

数値にはカード、モデル、日付が必ず添えられています。公表された数値とその方法は英語版
[README](../../README.md#measurements) と [docs/benchmarks.md](../benchmarks.md) にあります。

## ドキュメント

ページとプログラムが食い違う場合は、コードと `--help` が優先します。

- [docs/user/localization.md](../user/localization.md)：10 のインターフェース言語、カタログ、フォント、右から左へのレイアウト
- [docs/getting-started.md](../getting-started.md)：インストール、重みの取得、量子化、サーブ、curl、チャット、埋め込み
- [docs/user/studio.md](../user/studio.md)：スタジオとデスクトップアプリ
- [docs/configuration.md](../configuration.md)：すべての `serve` フラグと環境変数
- [docs/server-api.md](../server-api.md)、[docs/api-compat.md](../api-compat.md)：API のフィールドと方言

## ソースからビルド

上記の「クイックスタート」（4）と、Windows については [docs/windows.md](../windows.md) を参照してください。
`make test` で Rust テストを実行します。

## コントリビューションとセキュリティ

[CONTRIBUTING.md](../../CONTRIBUTING.md) と [SECURITY.md](../../SECURITY.md) を参照してください。

## ライセンス

Apache-2.0。[LICENSE](../../LICENSE) を参照してください。サードパーティのコードとライセンス：
[THIRD_PARTY.md](../../THIRD_PARTY.md)。

このページは英語版 [README](../../README.md) の内容を短くまとめたものです。矛盾がある場合は
英語版とコード、`--help` が優先します。
