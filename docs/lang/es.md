# fLLM — Español

fLLM es un motor de inferencia de modelos de lenguaje escrito en Rust, con una aplicación de
escritorio (chat, gestión de modelos) y un Studio web. Ejecuta los modelos **tal como se publican**:
los archivos GGUF y los checkpoints de Hugging Face (safetensors o PyTorch) se cargan directamente,
sin paso de conversión, y los pesos cuantizados **siguen cuantizados**: AWQ y GPTQ de 4 bits, FP8,
NVFP4, MXFP4, bitsandbytes NF4/FP4/Int8, MLX-Affine, EXL2 y EXL3 se calculan en su forma empaquetada
con núcleos nativos. Sirve API HTTP al estilo de OpenAI, Anthropic, Ollama, SGLang, TGI y llama.cpp
desde un solo puerto. Backend: CPU (AVX2, AVX-512, NEON), CUDA, Vulkan nativo, Metal, ROCm/HIP,
OpenGL y wgpu. El binario no necesita Python.

fLLM es joven. Lee la [sección Estado](../../README.md#status) para saber qué ha funcionado en cada
hardware.

La interfaz de la aplicación de escritorio y del Studio web existe en diez idiomas (inglés, alemán,
francés, español, portugués, ruso, chino simplificado, japonés, coreano y hebreo); el primer inicio
sigue el idioma de tu sistema y ofrece un selector antes de descargar nada. El idioma de la interfaz
nunca cambia lo que recibe el modelo. Ver [docs/user/localization.md](../user/localization.md).

## Inicio rápido

**1. Aplicación de escritorio** (Windows, Linux, macOS en Apple Silicon): descarga el archivo
`fllm-desktop-<sistema>` de la [última versión](https://github.com/Marco-Lu2508/fLLM/releases)
(uno con `-cuda` o `-rocm`/`-hip` para GPU NVIDIA o AMD), descomprímelo e inicia `fllm-app`.
Es un programa nativo (sin webview) que trae el motor. En el primer inicio muestra tu hardware y
sugiere modelos que caben en su memoria; elige uno y chatea. No necesitas terminal. Las aplicaciones
no están firmadas con un certificado del sistema, así que Windows puede mostrar un aviso.

**2. Binario de publicación** (línea de comandos; Linux x86_64/aarch64, macOS aarch64/x86_64, Windows x86_64):

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker** (imágenes en ghcr.io: `latest` para CPU, `cuda` para NVIDIA):

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. Desde el código** (Rust estable, un compilador de C, Git; las versiones CUDA necesitan además el CUDA Toolkit):

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test` ejecuta las pruebas de Rust. En Windows, ver [docs/windows.md](../windows.md).

## Qué sabe hacer

`serve` y `run` cargan archivos **GGUF** directamente. Un **checkpoint** (safetensors o PyTorch)
tampoco necesita un paso manual: una carpeta local, un archivo o un repositorio de Hugging Face con
pesos safetensors o PyTorch se lee directamente en la disposición GGUF en memoria, sin escribir un
archivo GGUF, y sus pesos cuantizados conservan su forma empaquetada. La caché es `FLLM_CACHE`, o si
no `$HF_HOME/hub`; `fllm-rs list` y `fllm-rs rm owner/repo` la gestionan.

Las tablas completas de formatos, arquitecturas, API, cuantización y hardware están en el
[README en inglés](../../README.md) y en las páginas enlazadas; esta página da el mismo contenido en
resumen y enlaza a las mismas fuentes. El código y `--help` mandan cuando una página y el programa
no coinciden.

## Estado

fLLM es joven. Lee la sección en inglés [Estado](../../README.md#status) para el estado por
hardware y por formato.

## Mediciones

Las cifras solo aparecen con tarjeta, modelo y fecha. Los números publicados y sus métodos están en
el [README en inglés](../../README.md#measurements) y en [docs/benchmarks.md](../benchmarks.md).

## Documentación

El código y `--help` mandan cuando una página y el programa no coinciden.

- [docs/user/localization.md](../user/localization.md): los diez idiomas de la interfaz, el catálogo, las fuentes y el diseño de derecha a izquierda
- [docs/getting-started.md](../getting-started.md): instalación, obtener pesos, cuantizar, servir, curl, chat, embeddings
- [docs/user/studio.md](../user/studio.md): el Studio y la aplicación de escritorio
- [docs/configuration.md](../configuration.md): cada opción de `serve` y variable de entorno
- [docs/server-api.md](../server-api.md), [docs/api-compat.md](../api-compat.md): campos y dialectos de la API

## Construir desde el código

Ver arriba, «Inicio rápido» (4), y [docs/windows.md](../windows.md) para Windows. `make test`
ejecuta las pruebas de Rust.

## Contribuir y seguridad

Ver [CONTRIBUTING.md](../../CONTRIBUTING.md) y [SECURITY.md](../../SECURITY.md).

## Licencia

Apache-2.0, ver [LICENSE](../../LICENSE). Código de terceros y licencias: [THIRD_PARTY.md](../../THIRD_PARTY.md).

Esta página resume el contenido del [README en inglés](../../README.md); en caso de contradicción
manda la versión en inglés junto con el código y `--help`.
