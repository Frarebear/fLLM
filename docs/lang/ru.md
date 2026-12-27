# fLLM — Русский

fLLM — это движок вывода языковых моделей на Rust с десктопным приложением (чат, управление
моделями) и веб-студией. Он выполняет модели **так, как они опубликованы**: файлы GGUF и
чекпоинты Hugging Face (safetensors или PyTorch) загружаются напрямую, без шага конвертации, а
квантованные веса **остаются квантованными**: AWQ и GPTQ 4-битные, FP8, NVFP4, MXFP4, bitsandbytes
NF4/FP4/Int8, MLX-Affine, EXL2 и EXL3 вычисляются в упакованной форме собственными ядрами. Он
отдаёт HTTP API в стиле OpenAI, Anthropic, Ollama, SGLang, TGI и llama.cpp с одного порта.
Бэкенды: CPU (AVX2, AVX-512, NEON), CUDA, нативный Vulkan, Metal, ROCm/HIP, OpenGL и wgpu.
Бинарному файлу Python не нужен.

fLLM молод. Прочитайте раздел [Статус](../../README.md#status), чтобы узнать, что реально
запускалось на каком железе.

Интерфейс десктопного приложения и веб-студии существует на десяти языках (английский, немецкий,
французский, испанский, португальский, русский, упрощённый китайский, японский, корейский и
иврит); первый запуск следует языку вашей системы и предлагает выбор до любой загрузки. Язык
интерфейса никогда не меняет то, что получает модель. См.
[docs/user/localization.md](../user/localization.md).

## Быстрый старт

**1. Десктопное приложение** (Windows, Linux, macOS на Apple Silicon): скачайте архив
`fllm-desktop-<система>` из [последнего выпуска](https://github.com/Marco-Lu2508/fLLM/releases)
(с `-cuda` или `-rocm`/`-hip` для GPU NVIDIA или AMD), распакуйте и запустите `fllm-app`.
Это нативная программа (без webview) с движком внутри. При первом запуске она показывает ваше
железо и предлагает модели, которые помещаются в его память; выберите одну и общайтесь. Терминал
не нужен. Приложения не подписаны системным сертификатом, поэтому Windows может показать
предупреждение.

**2. Релизный бинарник** (командная строка; Linux x86_64/aarch64, macOS aarch64/x86_64, Windows x86_64):

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker** (образы на ghcr.io: `latest` для CPU, `cuda` для NVIDIA):

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. Из исходников** (стабильный Rust, компилятор C, Git; сборкам CUDA дополнительно нужен CUDA Toolkit):

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test` запускает тесты Rust. На Windows см. [docs/windows.md](../windows.md).

## Что он умеет

`serve` и `run` загружают файлы **GGUF** напрямую. **Чекпоинту** (safetensors или PyTorch) ручной
шаг тоже не нужен: локальная папка, файл или репозиторий Hugging Face с весами safetensors или
PyTorch читается напрямую в раскладку GGUF в памяти, без записи файла GGUF, а его квантованные веса
сохраняют упакованную форму. Кэш — `FLLM_CACHE`, иначе `$HF_HOME/hub`; `fllm-rs list` и
`fllm-rs rm owner/repo` им управляют.

Полные таблицы форматов, архитектур, API, квантования и железа — в английском
[README](../../README.md) и на связанных страницах; эта страница даёт то же содержание кратко и
ссылается на те же источники. Код и `--help` главнее, когда страница и программа расходятся.

## Статус

fLLM молод. Прочитайте английский раздел [Статус](../../README.md#status) о состоянии по железу
и формату.

## Измерения

Цифры приводятся только с картой, моделью и датой. Опубликованные числа и их методы — в английском
[README](../../README.md#measurements) и в [docs/benchmarks.md](../benchmarks.md).

## Документация

Код и `--help` главнее, когда страница и программа расходятся.

- [docs/user/localization.md](../user/localization.md): десять языков интерфейса, каталог, шрифты и раскладка справа налево
- [docs/getting-started.md](../getting-started.md): установка, получение весов, квантование, сервер, curl, чат, эмбеддинги
- [docs/user/studio.md](../user/studio.md): студия и десктопное приложение
- [docs/configuration.md](../configuration.md): каждый флаг `serve` и переменная окружения
- [docs/server-api.md](../server-api.md), [docs/api-compat.md](../api-compat.md): поля и диалекты API

## Сборка из исходников

См. выше «Быстрый старт» (4) и [docs/windows.md](../windows.md) для Windows. `make test` запускает
тесты Rust.

## Вклад и безопасность

См. [CONTRIBUTING.md](../../CONTRIBUTING.md) и [SECURITY.md](../../SECURITY.md).

## Лицензия

Apache-2.0, см. [LICENSE](../../LICENSE). Сторонний код и лицензии: [THIRD_PARTY.md](../../THIRD_PARTY.md).

Эта страница кратко повторяет содержание английского [README](../../README.md); при расхождениях
главнее английская версия вместе с кодом и `--help`.
