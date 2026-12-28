# fLLM

fLLM ist eine LLM-Inferenz-Engine in Rust, mit Desktop-App (Chat, Programmier-Agent und Modellverwaltung)
darauf. Sie führt Modelle **so aus, wie sie veröffentlicht sind**: GGUF-Dateien (alle 38 registrierten ggml-Speichertypen, einschließlich der K-
und IQ-Quantisierungen) und Hugging-Face-Checkpoints in safetensors- oder PyTorch-Form laden direkt, ohne Umwandlungsschritt und
ohne geschriebene GGUF-Datei, und quantisierte Gewichte **bleiben quantisiert**: AWQ und GPTQ 4-Bit (einschließlich Act-Order), FP8 (pro Tensor
und blockweise), NVFP4, MXFP4, bitsandbytes NF4 / FP4 / Int8, MLX-Affine (2 bis 8 Bit), EXL2 und EXL3 werden in
ihrer gepackten Form von nativen Kernen berechnet, wo immer ein Backend einen kennt (die Tabellen unten sagen wo; nichts wird auf
16 Bit erweitert, wenn keine Tabelle das sagt). Sie quantisiert und bedient HTTP-APIs
im Stil von OpenAI, Anthropic, Ollama, SGLang, TGI und llama.cpp aus einem Port. Backends: die CPU (AVX2, AVX-512, NEON), CUDA, natives Vulkan,
Metal, ROCm/HIP, OpenGL und wgpu (Vulkan, Metal, DirectX 12) sowie SYCL-, Intel-NPU- und TPU-Pfade in verschiedenen Zuständen. Sie hat auch einen Terminal-Chat
(`fllm-rs run`), einen kopflosen Programmier-Agenten und ein Telegram-/Matrix-Gateway, Encoder- und Embedding-Modelle sowie Bildeingabe
(SigLIP-/Idefics3-Projektoren, Qwen-VL).

Blockdiffusionsmodelle (Nemotron-Labs-Diffusion, SDAR) füllen einen ganzen Token-Block in wenigen parallelen Durchläufen statt eines Tokens pro Durchlauf (DiffusionGemma wird beim Laden mit seiner Begründung abgelehnt); auf einer CPU an der Referenze-Schwelle sind sie langsamer als ein Token pro Durchlauf (294 Token in 301 Referenzdurchläufen), siehe [docs/diffusion-language-models.md](docs/diffusion-language-models.md).

Der Rust-Workspace (`rust/engine`, `rust/checkpoint`, `rust/gguf-probe`) hat keine llama.cpp- oder GGML-Abhängigkeit. Die einzigen Nicht-Rust-Quellen sind die GPU-Kerne (CUDA, HIP, Metal, SYCL, Shader), die
nur kompiliert werden, wenn das passende Cargo-Feature an ist; einige CUDA-Teile sind von vLLM (Marlin),
CUTLASS und FlashInfer angepasst, siehe [THIRD_PARTY.md](THIRD_PARTY.md). Das Binary braucht kein Python.

fLLM ist jung. Lies [Status](#status), was tatsächlich auf welcher Hardware gelaufen ist.

Die Oberfläche der Desktop-App und des Web-Studios gibt es in zehn Sprachen
(Englisch, Deutsch, Französisch, Spanisch, Portugiesisch, Russisch, Chinesisch (vereinfacht),
Japanisch, Koreanisch und Hebräisch); der erste Start folgt deiner Systemsprache und bietet
einen Auswähler an, bevor irgendetwas heruntergeladen wird. Die Sprache der Oberfläche ändert nie, was das Modell
bekommt. Siehe [docs/user/localization.md](docs/user/localization.md).

## Schnellstart

**1. Desktop-App** (Windows, Linux, macOS auf Apple Silicon): Lade das Archiv `fllm-desktop-<system>` aus der
[neuesten Veröffentlichung](https://github.com/Marco-Lu2508/fLLM/releases) herunter (eines mit `-cuda` oder `-rocm`/`-hip` für NVIDIA- oder AMD-GPUs), entpacke es und starte `fllm-app`.
Es ist ein natives Programm (kein Webview) und bringt die Engine mit. Beim ersten Start zeigt es deine Hardware und
schlägt Modelle vor, die in ihren Speicher passen; wähle eines und chatte. Kein Terminal nötig. Die Apps sind nicht mit einem Systemzertifikat signiert, sodass Windows eine Warnung zeigen kann ([docs/user/desktop.md](docs/user/desktop.md)).

**2. Release-Binary** (Kommandozeile; Linux x86_64/aarch64, macOS aarch64/x86_64, Windows x86_64):

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh        # Linux, macOS -> ~/.local/bin/fllm-rs
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M           # lädt das Modell einmal herunter und chattet dann im Terminal
```

Jede Veröffentlichung hat Archive für Linux (musl und gnu, x86_64 und aarch64), macOS (aarch64 und x86_64) und Windows
(`fllm-windows-x86_64-msvc.zip`), jeweils mit einer `.sha256`-Datei; 0.x-Veröffentlichungen sind als Pre-Releases markiert. Die Archive
sind mit dem Feature `rust-gpu` gebaut (CPU, Vulkan, Metal, DirectX 12 über wgpu); die Linux-`gnu`- und Desktop-Builds enthalten auch das native Vulkan-Backend. CUDA- und ROCm-Archive sind optionale Release-Assets, die auf der Release-Seite stehen, wenn ihr Build gelang; sonst nutze das CUDA-Image oder baue mit `--features cuda`.

**3. Docker** (Images auf ghcr.io: `latest` für CPU, linux/amd64 und linux/arm64; `cuda` für linux/amd64):

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -it --rm --gpus all -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:cuda run unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

Das CUDA-Image braucht nur den NVIDIA-Treiber (und das NVIDIA Container Toolkit unter Linux), siehe
[docs/quickstart-windows-linux.md](docs/quickstart-windows-linux.md) und [docs/docker.md](docs/docker.md).

**4. Aus den Quellen** (Rust stable, ein C-Compiler, Git; CUDA-Builds brauchen zusätzlich das CUDA-Toolkit):

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

```sh
cargo build --release --locked -p fllm-engine --features "rust-gpu,cuda" --bin fllm-rs    # plus CUDA, braucht nvcc
FLLM_CUDA_ARCHS=120 cargo build --release --locked -p fllm-engine --features cuda          # eine GPU-Generation, schneller
FLLM_CUDA_JOBS=4 cargo build --release --locked -p fllm-engine --features cuda            # nvcc-Aufrufe zugleich (Standard: einer pro Kern, weniger, wenn Speicher knapp ist)
./install.sh --build                                                                       # bauen und nach ~/.local/bin installieren
```

| Cargo-Feature | Fügt hinzu |
| --- | --- |
| (keins) | nur CPU (plus das Standard-Feature `avx512` auf x86-64 und `npu-openvino`, das die OpenVINO-Laufzeit nur lädt, wenn eine installiert ist) |
| `rust-gpu` | wgpu-Backends: Vulkan, Metal, DirectX 12 (was `make`, `install.sh`, die Release-Binaries und das CPU-Image nutzen) |
| `cuda` | NVIDIA-Kerne, kompiliert mit nvcc (Architekturen aus `FLLM_CUDA_ARCHS`) |
| `avx512` | x86-64-AVX-512-/AMX-CPU-Kerne; **standardmäßig an** (`--no-default-features` lässt sie weg; zur Laufzeit per CPUID gewählt, sodass das Binary auf jeder x86-64-CPU läuft) |
| `npu-openvino` | Intel-NPU-Backend (experimentell, L2 auf einem PC); **standardmäßig an**, lädt die OpenVINO-Laufzeit zur Laufzeit (`fllm-rs npu-setup`); siehe [docs/backends.md](docs/backends.md) Abschnitt 6 |
| `npu-xdna-native` | AMD-XDNA-NPU mit fLLMs eigenen Kernen über XRT (L1 auf einem Laptop); **standardmäßig an**, öffnet eine kleine Hilfsbibliothek und XRT zur Laufzeit, nichts ist verlinkt (`fllm-rs amd-npu build-shim`); siehe [docs/npu-xdna.md](docs/npu-xdna.md) |
| `hip`, `sycl`, `vulkan`, `metal`, `tpu-pjrt` | optionale native Backends; die Teststufe unterscheidet sich je Backend (Metal: Kernelprüfungen in CI, andere L0), siehe [docs/backends.md](docs/backends.md) |

`make test` führt die Rust-Tests aus. Unter Windows siehe [docs/windows.md](docs/windows.md).

## Was es kann

### Modelle und Formate

`serve` und `run` laden **GGUF**-Dateien direkt. Ein **Checkpoint** (safetensors oder PyTorch) braucht ebenfalls keinen manuellen Schritt: ein lokales
Verzeichnis oder eine Datei, oder ein Hugging-Face-Repository mit safetensors- oder PyTorch-Gewichten, wird beim Laden in das GGUF-Tensorlayout gelesen
im Speicher, ohne dass eine GGUF-Datei geschrieben wird, und seine quantisierten Gewichte behalten ihre gepackte Form (`--no-direct-load` oder
`FLLM_NO_DIRECT_LOAD=1` wandelt stattdessen in eine gecachte GGUF um; `fllm-rs convert` schreibt eine von dir benannte Datei). Ein Repository ohne GGUF-Dateien wird heruntergeladen, seine Architektur wird zuerst aus `config.json` geprüft, und ein unbekanntes `model_type` wird abgelehnt. Der
Cache ist `FLLM_CACHE`, sonst `$HF_HOME/hub`; `fllm-rs list` und `fllm-rs rm owner/repo` verwalten ihn, auch die GGUF-Dateien, die
`--no-direct-load` gemacht hat.

Die vollständigen Tabellen zu Formaten, Architekturen, APIs, Quantisierung und Hardware stehen in der englischen [README.md](README.md) und in den verlinkten Dokumentseiten; diese deutsche Seite trägt denselben Inhalt in Kurzform und verlinkt auf dieselben Quellen. Maßgeblich sind Code und `--help`, wo eine Seite und das Programm uneinig sind.

## Status

fLLM ist jung. Lies den englischen Abschnitt [Status](README.md#status) für den Stand je Hardware und Format. Modelle in den üblichen GGUF-Quantisierungen liefen auf echten Dateien; große gepackte Checkpoints wurden nicht Ende-zu-Ende gefahren (siehe englische README).

## Messungen

Messwerte stehen nur mit Karte, Modell und Datum. Die veröffentlichten Zahlen und ihre Methoden stehen in der englischen [README.md](README.md#measurements) und in [docs/benchmarks.md](docs/benchmarks.md).

## Dokumentation

Der Code und `--help` sind maßgeblich, wo eine Seite und das Programm uneinig sind.

- [docs/user/localization.md](docs/user/localization.md): die zehn Oberflächensprachen, Katalog, Schriften und Rechts-nach-links-Layout
- [docs/getting-started.md](docs/getting-started.md): Installation, Gewichte holen, quantisieren, bedienen, curl, chatten, Embeddings
- [docs/user/studio.md](docs/user/studio.md): Studio und Desktop-App
- [docs/user/commands.md](docs/user/commands.md): jeder `fllm-rs`-Unterbefehl
- [docs/configuration.md](docs/configuration.md): jedes `serve`-Flag und jede Umgebungsvariable
- [docs/server-api.md](docs/server-api.md), [docs/api-compat.md](docs/api-compat.md): API-Felder und -Dialekte

## Aus den Quellen bauen

Siehe oben unter „Schnellstart“ (Abschnitt 4) und [docs/windows.md](docs/windows.md) für Windows. `make test` führt die Rust-Tests aus.

## Mitwirken und Sicherheit

Siehe [CONTRIBUTING.md](CONTRIBUTING.md) und [SECURITY.md](SECURITY.md).

## Lizenz

Apache-2.0, siehe [LICENSE](LICENSE). Drittanbieter-Code und Lizenzen: [THIRD_PARTY.md](THIRD_PARTY.md).

Diese deutsche README trägt denselben Inhalt wie die englische [README.md](README.md) in Kurzform; bei Widersprüchen gilt die englische Fassung zusammen mit Code und `--help`.
