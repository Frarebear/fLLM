# fLLM — Français

fLLM est un moteur d'inférence de modèles de langage écrit en Rust, avec une application de bureau
(Chat, gestion des modèles) et un Studio web. Il exécute les modèles **tels qu'ils sont publiés** :
les fichiers GGUF et les checkpoints Hugging Face (safetensors ou PyTorch) se chargent directement,
sans étape de conversion, et les poids quantifiés **restent quantifiés** : AWQ et GPTQ 4 bits,
FP8, NVFP4, MXFP4, bitsandbytes NF4/FP4/Int8, MLX-Affine, EXL2 et EXL3 sont calculés dans leur forme
compactée par des noyaux natifs. Il sert des API HTTP au style OpenAI, Anthropic, Ollama, SGLang,
TGI et llama.cpp depuis un seul port. Backend : CPU (AVX2, AVX-512, NEON), CUDA, Vulkan natif,
Metal, ROCm/HIP, OpenGL et wgpu. Le binaire n'a besoin d'aucun Python.

fLLM est jeune. Lis la [section Statut](../../README.md#status) pour savoir ce qui a réellement
tourné sur quel matériel.

L'interface de l'application de bureau et du Studio web existe en dix langues (anglais, allemand,
français, espagnol, portugais, russe, chinois simplifié, japonais, coréen et hébreu) ; le premier
lancement suit la langue de ton système et propose un sélecteur avant tout téléchargement. La langue
de l'interface ne change jamais ce que le modèle reçoit. Voir
[docs/user/localization.md](../user/localization.md).

## Démarrage rapide

**1. Application de bureau** (Windows, Linux, macOS sur Apple Silicon) : télécharge l'archive
`fllm-desktop-<système>` depuis la [dernière publication](https://github.com/Marco-Lu2508/fLLM/releases)
(une avec `-cuda` ou `-rocm`/`-hip` pour les GPU NVIDIA ou AMD), décompresse-la et lance `fllm-app`.
C'est un programme natif (pas de webview) qui embarque le moteur. Au premier lancement, il affiche ton
matériel et propose des modèles adaptés à sa mémoire ; choisis-en un et discute. Aucun terminal requis.
Les applications ne sont pas signées avec un certificat système, Windows peut donc afficher un avertissement.

**2. Binaire de publication** (ligne de commande ; Linux x86_64/aarch64, macOS aarch64/x86_64, Windows x86_64) :

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker** (images sur ghcr.io : `latest` pour CPU, `cuda` pour NVIDIA) :

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. Depuis les sources** (Rust stable, un compilateur C, Git ; les builds CUDA exigent en plus le CUDA Toolkit) :

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test` lance les tests Rust. Sous Windows, voir [docs/windows.md](../windows.md).

## Ce qu'il sait faire

`serve` et `run` chargent les fichiers **GGUF** directement. Un **checkpoint** (safetensors ou
PyTorch) n'a pas besoin d'étape manuelle : un dossier local, un fichier, ou un dépôt Hugging Face
avec des poids safetensors ou PyTorch est lu directement dans la disposition GGUF en mémoire, sans
écrire de fichier GGUF, et ses poids quantifiés gardent leur forme compactée. Le cache est
`FLLM_CACHE`, sinon `$HF_HOME/hub` ; `fllm-rs list` et `fllm-rs rm owner/repo` le gèrent.

Les tableaux complets des formats, architectures, API, quantification et matériel sont dans la
[README anglaise](../../README.md) et les pages liées ; cette page donne le même contenu en résumé
et renvoie aux mêmes sources. Le code et `--help` font foi quand une page et le programme divergent.

## Statut

fLLM est jeune. Lis la section anglaise [Statut](../../README.md#status) pour l'état par matériel
et par format.

## Mesures

Les chiffres ne sont donnés qu'avec la carte, le modèle et la date. Les nombres publiés et leurs
méthodes sont dans la [README anglaise](../../README.md#measurements) et
[docs/benchmarks.md](../benchmarks.md).

## Documentation

Le code et `--help` font foi quand une page et le programme divergent.

- [docs/user/localization.md](../user/localization.md) : les dix langues de l'interface, le catalogue, les polices et le sens droite-à-gauche
- [docs/getting-started.md](../getting-started.md) : installation, récupération des poids, quantification, service, curl, chat, embeddings
- [docs/user/studio.md](../user/studio.md) : le Studio et l'application de bureau
- [docs/configuration.md](../configuration.md) : chaque option de `serve` et variable d'environnement
- [docs/server-api.md](../server-api.md), [docs/api-compat.md](../api-compat.md) : champs et dialectes des API

## Construire depuis les sources

Voir ci-dessus, « Démarrage rapide » (4), et [docs/windows.md](../windows.md) pour Windows.
`make test` lance les tests Rust.

## Contribuer et sécurité

Voir [CONTRIBUTING.md](../../CONTRIBUTING.md) et [SECURITY.md](../../SECURITY.md).

## Licence

Apache-2.0, voir [LICENSE](../../LICENSE). Code tiers et licences : [THIRD_PARTY.md](../../THIRD_PARTY.md).

Cette page reprend le contenu de la [README anglaise](../../README.md) en résumé ; en cas de
contradiction, la version anglaise avec le code et `--help` fait foi.
