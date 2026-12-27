# fLLM — 简体中文

fLLM 是用 Rust 编写的语言模型推理引擎，带桌面应用（聊天、模型管理）和网页版 Studio。
它**按发布原样**运行模型：GGUF 文件和 Hugging Face 检查点（safetensors 或 PyTorch）可直接
加载，无需转换步骤，量化权重**保持量化**：AWQ 和 GPTQ 4 位、FP8、NVFP4、MXFP4、
bitsandbytes NF4/FP4/Int8、MLX-Affine、EXL2 和 EXL3 都由原生内核以打包形式计算。它在一个
端口上提供 OpenAI、Anthropic、Ollama、SGLang、TGI 和 llama.cpp 风格的 HTTP API。后端：CPU
（AVX2、AVX-512、NEON）、CUDA、原生 Vulkan、Metal、ROCm/HIP、OpenGL 和 wgpu。二进制不需要
Python。

fLLM 还年轻。请阅读[状态](../../README.md#status)一节，了解每个硬件上实际运行过什么。

桌面应用和网页版 Studio 的界面有十种语言（英语、德语、法语、西班牙语、葡萄牙语、俄语、
简体中文、日语、韩语和希伯来语）；首次启动会跟随系统语言，并在下载任何内容之前提供语言
选择器。界面语言永远不会改变模型收到的内容。见
[docs/user/localization.md](../user/localization.md)。

## 快速开始

**1. 桌面应用**（Windows、Linux、Apple Silicon 上的 macOS）：从
[最新发布](https://github.com/Marco-Lu2508/fLLM/releases)下载 `fllm-desktop-<系统>` 压缩包
（NVIDIA 或 AMD 显卡选带 `-cuda` 或 `-rocm`/`-hip` 的），解压后启动 `fllm-app`。这是原生程序
（没有网页视图），自带引擎。首次启动会显示你的硬件，并推荐能装进内存的模型；选一个就可以
聊天，无需终端。应用没有系统证书签名，Windows 可能会显示警告。

**2. 发布二进制**（命令行；Linux x86_64/aarch64、macOS aarch64/x86_64、Windows x86_64）：

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker**（镜像在 ghcr.io：`latest` 为 CPU 版，`cuda` 为 NVIDIA 版）：

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. 从源码构建**（稳定版 Rust、一个 C 编译器、Git；CUDA 构建还需要 CUDA Toolkit）：

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test` 运行 Rust 测试。Windows 见 [docs/windows.md](../windows.md)。

## 它能做什么

`serve` 和 `run` 直接加载 **GGUF** 文件。**检查点**（safetensors 或 PyTorch）也不需要手动
步骤：本地文件夹、文件，或带 safetensors/PyTorch 权重的 Hugging Face 仓库，会直接按 GGUF
张量布局读入内存，不写 GGUF 文件，量化权重保持打包形式。缓存是 `FLLM_CACHE`，否则是
`$HF_HOME/hub`；`fllm-rs list` 和 `fllm-rs rm owner/repo` 管理它。

格式、架构、API、量化和硬件的完整表格在英文 [README](../../README.md) 和链接的页面里；
本页给出相同内容的简要版，并链接到同样的来源。页面与程序不一致时，以代码和 `--help` 为准。

## 状态

fLLM 还年轻。请阅读英文[状态](../../README.md#status)一节，了解每种硬件和格式的状态。

## 测量数据

数字只带显卡、模型和日期给出。已发布的数字及其方法在英文
[README](../../README.md#measurements) 和 [docs/benchmarks.md](../benchmarks.md) 中。

## 文档

页面与程序不一致时，以代码和 `--help` 为准。

- [docs/user/localization.md](../user/localization.md)：十种界面语言、目录、字体和从右到左的布局
- [docs/getting-started.md](../getting-started.md)：安装、获取权重、量化、服务、curl、聊天、嵌入
- [docs/user/studio.md](../user/studio.md)：Studio 和桌面应用
- [docs/configuration.md](../configuration.md)：每个 `serve` 选项和环境变量
- [docs/server-api.md](../server-api.md)、[docs/api-compat.md](../api-compat.md)：API 字段和方言

## 从源码构建

见上文“快速开始”第 4 步，Windows 见 [docs/windows.md](../windows.md)。`make test` 运行 Rust 测试。

## 贡献与安全

见 [CONTRIBUTING.md](../../CONTRIBUTING.md) 和 [SECURITY.md](../../SECURITY.md)。

## 许可证

Apache-2.0，见 [LICENSE](../../LICENSE)。第三方代码和许可证：[THIRD_PARTY.md](../../THIRD_PARTY.md)。

本页是英文 [README](../../README.md) 内容的简要版；如有出入，以英文版以及代码和 `--help` 为准。
