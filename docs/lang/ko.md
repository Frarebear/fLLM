# fLLM — 한국어

fLLM는 Rust로 작성된 언어 모델 추론 엔진으로, 데스크톱 앱(채팅, 모델 관리)과 웹 스튜디오를
갖추고 있습니다. 모델을 **게시된 그대로** 실행합니다: GGUF 파일과 Hugging Face 체크포인트
(safetensors 또는 PyTorch)는 변환 단계 없이 바로 로드되며, 양자화된 가중치는 **양자화된 채로**
유지됩니다. AWQ와 GPTQ 4비트, FP8, NVFP4, MXFP4, bitsandbytes NF4/FP4/Int8, MLX-Affine,
EXL2와 EXL3는 네이티브 커널이 패킹된 형태로 계산합니다. 하나의 포트에서 OpenAI, Anthropic,
Ollama, SGLang, TGI, llama.cpp 스타일의 HTTP API를 제공합니다. 백엔드는 CPU(AVX2, AVX-512,
NEON), CUDA, 네이티브 Vulkan, Metal, ROCm/HIP, OpenGL, wgpu입니다. 바이너리는 Python이
필요 없습니다.

fLLM은 아직 어린 프로젝트입니다. 어떤 하드웨어에서 실제로 무엇이 실행되었는지는
[상태](../../README.md#status)를 읽어 보세요.

데스크톱 앱과 웹 스튜디오의 인터페이스는 열 가지 언어(영어, 독일어, 프랑스어, 스페인어,
포르투갈어, 러시아어, 중국어 간체, 일본어, 한국어, 히브리어)를 지원합니다. 첫 실행에서는
시스템 언어를 따르며, 아무것도 다운로드하기 전에 언어 선택기를 제공합니다. 인터페이스 언어는
모델이 받는 내용을 절대 바꾸지 않습니다. [docs/user/localization.md](../user/localization.md)를
참조하세요.

## 빠른 시작

**1. 데스크톱 앱**(Windows, Linux, Apple Silicon macOS): [최신 릴리스](https://github.com/Marco-Lu2508/fLLM/releases)에서
`fllm-desktop-<시스템>` 아카이브(NVIDIA/AMD GPU용은 `-cuda` 또는 `-rocm`/`-hip` 포함)를
다운로드해 압축을 풀고 `fllm-app`을 실행하세요. 웹뷰가 아닌 네이티브 프로그램이며 엔진을
포함합니다. 첫 실행 시 하드웨어를 보여 주고 메모리에 맞는 모델을 제안합니다. 하나를 골라
채팅을 시작하세요. 터미널이 필요 없습니다. 앱은 시스템 인증서로 서명되지 않았으므로 Windows에서
경고가 표시될 수 있습니다.

**2. 릴리스 바이너리**(명령줄; Linux x86_64/aarch64, macOS aarch64/x86_64, Windows x86_64):

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker**(이미지는 ghcr.io: `latest`는 CPU용, `cuda`는 NVIDIA용):

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. 소스에서 빌드**(안정 Rust, C 컴파일러, Git; CUDA 빌드에는 CUDA Toolkit도 필요):

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test`가 Rust 테스트를 실행합니다. Windows는 [docs/windows.md](../windows.md)를 참조하세요.

## 할 수 있는 것

`serve`와 `run`은 **GGUF** 파일을 직접 로드합니다. **체크포인트**(safetensors 또는 PyTorch)도
수동 단계가 필요 없습니다: 로컬 폴더, 파일 또는 safetensors/PyTorch 가중치가 있는 Hugging Face
저장소는 GGUF 파일을 쓰지 않고 메모리의 GGUF 텐서 레이아웃으로 직접 읽히며, 양자화된 가중치는
패킹된 형태를 유지합니다. 캐시는 `FLLM_CACHE`, 없으면 `$HF_HOME/hub`이며, `fllm-rs list`와
`fllm-rs rm owner/repo`가 관리합니다.

형식, 아키텍처, API, 양자화, 하드웨어의 전체 표는 영어 [README](../../README.md)와 링크된
페이지에 있습니다. 이 페이지는 같은 내용을 짧게 요약하고 같은 출처로 링크합니다. 페이지와
프로그램이 다르면 코드와 `--help`가 우선합니다.

## 상태

fLLM은 아직 어린 프로젝트입니다. 하드웨어와 형식별 상태는 영어
[상태](../../README.md#status) 섹션을 읽어 보세요.

## 측정값

수치는 카드, 모델, 날짜와 함께만 제시됩니다. 공개된 수치와 방법은 영어
[README](../../README.md#measurements)와 [docs/benchmarks.md](../benchmarks.md)에 있습니다.

## 문서

페이지와 프로그램이 다르면 코드와 `--help`가 우선합니다.

- [docs/user/localization.md](../user/localization.md): 열 가지 인터페이스 언어, 카탈로그, 폰트, 오른쪽에서 왼쪽으로의 레이아웃
- [docs/getting-started.md](../getting-started.md): 설치, 가중치 받기, 양자화, 서빙, curl, 채팅, 임베딩
- [docs/user/studio.md](../user/studio.md): 스튜디오와 데스크톱 앱
- [docs/configuration.md](../configuration.md): 모든 `serve` 플래그와 환경 변수
- [docs/server-api.md](../server-api.md), [docs/api-compat.md](../api-compat.md): API 필드와 방언

## 소스에서 빌드

위의 "빠른 시작"(4)과 Windows 관련 [docs/windows.md](../windows.md)를 참조하세요. `make test`가
Rust 테스트를 실행합니다.

## 기여와 보안

[CONTRIBUTING.md](../../CONTRIBUTING.md)와 [SECURITY.md](../../SECURITY.md)를 참조하세요.

## 라이선스

Apache-2.0. [LICENSE](../../LICENSE)를 참조하세요. 타사 코드와 라이선스: [THIRD_PARTY.md](../../THIRD_PARTY.md).

이 페이지는 영어 [README](../../README.md) 내용을 짧게 요약한 것입니다. 내용이 겹치지 않을
경우 영어 버전과 코드, `--help`가 우선합니다.
