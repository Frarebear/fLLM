# fLLM — Português (Brasil)

O fLLM é um motor de inferência de modelos de linguagem escrito em Rust, com aplicativo para desktop
(chat, gestão de modelos) e um Studio web. Ele executa os modelos **como são publicados**: arquivos
GGUF e checkpoints do Hugging Face (safetensors ou PyTorch) carregam direto, sem etapa de conversão,
e os pesos quantizados **continuam quantizados**: AWQ e GPTQ de 4 bits, FP8, NVFP4, MXFP4,
bitsandbytes NF4/FP4/Int8, MLX-Affine, EXL2 e EXL3 são calculados em sua forma empacotada por kernels
nativos. Ele serve APIs HTTP no estilo OpenAI, Anthropic, Ollama, SGLang, TGI e llama.cpp a partir
de uma única porta. Backend: CPU (AVX2, AVX-512, NEON), CUDA, Vulkan nativo, Metal, ROCm/HIP,
OpenGL e wgpu. O binário não precisa de Python.

O fLLM é novo. Leia a [seção Status](../../README.md#status) para saber o que rodou em cada hardware.

A interface do aplicativo para desktop e do Studio web existe em dez idiomas (inglês, alemão,
francês, espanhol, português, russo, chinês simplificado, japonês, coreano e hebraico); a primeira
execução segue o idioma do seu sistema e oferece um seletor antes de baixar qualquer coisa. O idioma
da interface nunca muda o que o modelo recebe. Veja [docs/user/localization.md](../user/localization.md).

## Início rápido

**1. Aplicativo para desktop** (Windows, Linux, macOS em Apple Silicon): baixe o arquivo
`fllm-desktop-<sistema>` da [versão mais recente](https://github.com/Marco-Lu2508/fLLM/releases)
(um com `-cuda` ou `-rocm`/`-hip` para GPUs NVIDIA ou AMD), descompacte e inicie `fllm-app`.
É um programa nativo (sem webview) que traz o motor. Na primeira execução ele mostra seu hardware e
sugere modelos que cabem na memória; escolha um e converse. Nenhum terminal é necessário. Os
aplicativos não são assinados com certificado do sistema, então o Windows pode mostrar um aviso.

**2. Binário de lançamento** (linha de comando; Linux x86_64/aarch64, macOS aarch64/x86_64, Windows x86_64):

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker** (imagens em ghcr.io: `latest` para CPU, `cuda` para NVIDIA):

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. A partir do código** (Rust estável, um compilador C, Git; builds CUDA precisam ainda do CUDA Toolkit):

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test` executa os testes Rust. No Windows, veja [docs/windows.md](../windows.md).

## O que ele faz

`serve` e `run` carregam arquivos **GGUF** direto. Um **checkpoint** (safetensors ou PyTorch) também
não precisa de etapa manual: uma pasta local, um arquivo ou um repositório do Hugging Face com pesos
safetensors ou PyTorch é lido direto no layout GGUF em memória, sem escrever um arquivo GGUF, e seus
pesos quantizados mantêm a forma empacotada. O cache é `FLLM_CACHE`, ou então `$HF_HOME/hub`;
`fllm-rs list` e `fllm-rs rm owner/repo` o gerenciam.

As tabelas completas de formatos, arquiteturas, APIs, quantização e hardware estão no
[README em inglês](../../README.md) e nas páginas vinculadas; esta página traz o mesmo conteúdo em
resumo e aponta para as mesmas fontes. O código e `--help` valem quando uma página e o programa
divergem.

## Status

O fLLM é novo. Leia a seção em inglês [Status](../../README.md#status) para o estado por hardware
e por formato.

## Medições

Os números só aparecem com placa, modelo e data. Os números publicados e seus métodos estão no
[README em inglês](../../README.md#measurements) e em [docs/benchmarks.md](../benchmarks.md).

## Documentação

O código e `--help` valem quando uma página e o programa divergem.

- [docs/user/localization.md](../user/localization.md): os dez idiomas da interface, o catálogo, as fontes e o layout da direita para a esquerda
- [docs/getting-started.md](../getting-started.md): instalação, obter pesos, quantizar, servir, curl, chat, embeddings
- [docs/user/studio.md](../user/studio.md): o Studio e o aplicativo para desktop
- [docs/configuration.md](../configuration.md): cada opção do `serve` e variável de ambiente
- [docs/server-api.md](../server-api.md), [docs/api-compat.md](../api-compat.md): campos e dialetos da API

## Compilar a partir do código

Veja acima, «Início rápido» (4), e [docs/windows.md](../windows.md) para o Windows. `make test`
executa os testes Rust.

## Contribuir e segurança

Veja [CONTRIBUTING.md](../../CONTRIBUTING.md) e [SECURITY.md](../../SECURITY.md).

## Licença

Apache-2.0, veja [LICENSE](../../LICENSE). Código de terceiros e licenças: [THIRD_PARTY.md](../../THIRD_PARTY.md).

Esta página resume o conteúdo do [README em inglês](../../README.md); em caso de divergência, vale
a versão em inglês junto com o código e `--help`.
