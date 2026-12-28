<div dir="rtl">

# fLLM — עברית

fLLM הוא מנוע הסקה למודלי שפה ב-Rust, עם אפליקציית שולחן עבודה (צ\u05f3אט, ניהול מודלים) וסטודיו אינטרנט.
הוא מריץ מודלים **כפי שהם מתפרסמים**: קבצי GGUF ונקודות בדיקה של Hugging Face (safetensors או
PyTorch) נטענים ישירות, ללא שלב המרה, והמשקלים המקוונטטים **נשארים מקוונטים**: AWQ ו-GPTQ של
4 ביטים, FP8, NVFP4, MXFP4, bitsandbytes NF4/FP4/Int8, MLX-Affine, EXL2 ו-EXL3 מחושבים בצורתם
הדחוסה על ידי ליבות מקוריות. הוא מגיש ממשקי HTTP בסגנון OpenAI, Anthropic, Ollama, SGLang,
TGI ו-llama.cpp מפורט אחד. מנועים: CPU (AVX2, AVX-512, NEON), CUDA, Vulkan מקורי, Metal,
ROCm/HIP, OpenGL ו-wgpu. הבינארי אינו זקוק ל-Python.

fLLM צעיר. קרא את [קטע הסטטוס](../../README.md#status) כדי לדעת מה באמת רץ על איזו חומרה.

הממשק של אפליקציית שולחן העבודה והסטודיו באינטרנט קיים בעשר שפות (אנגלית, גרמנית, צרפתית,
ספרדית, פורטוגלית, רוסית, סינית מפושטת, יפנית, קוריאנית ועברית); ההפעלה הראשונה עוקבת אחרי שפת
המערכת שלך ומציעה בורר לפני שמורידים דבר. שפת הממשק לעולם אינה משנה את מה שהמודל מקבל. ראה
[docs/user/localization.md](../user/localization.md).

## התחלה מהירה

**1. אפליקציית שולחן עבודה** (Windows, Linux, macOS על Apple Silicon): הורד את ארכיון
`fllm-desktop-<מערכת>` מה[מהדורה האחרונה](https://github.com/Marco-Lu2508/fLLM/releases)
(אחד עם `-cuda` או `-rocm`/`-hip` לכרטיסי NVIDIA או AMD), פרק אותו והפעל את `fllm-app`.
זו תוכנית מקורית (ללא webview) ומביאה איתה את המנוע. בהפעלה הראשונה היא מציגה את החומרה שלך
ומציעה מודלים שמתאימים לזיכרון שלה; בחר אחד והתחל צ\u05f3אט. אין צורך בטרמינל. האפליקציות אינן חתומות
באישור מערכת, כך ש-Windows עשויה להציג אזהרה.

**2. בינארי של מהדורה** (שורת פקודה; Linux x86_64/aarch64, macOS aarch64/x86_64, Windows x86_64):

```sh
git clone https://github.com/Marco-Lu2508/fLLM && cd fLLM
curl -fsSL https://raw.githubusercontent.com/Marco-Lu2508/fLLM/main/install.sh | sh
./run.sh run unsloth/Qwen3.5-9B-GGUF:Q4_K_M
```

**3. Docker** (תמונות ב-ghcr.io: `latest` ל-CPU, `cuda` ל-NVIDIA):

```sh
docker run -it --rm -v fllm:/home/fllm/.cache ghcr.io/marco-lu2508/fllm:latest run unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M
docker run -d --gpus all -v fllm:/home/fllm/.cache -p 8000:8000 ghcr.io/marco-lu2508/fllm:cuda \
    serve --model unsloth/Qwen3.5-9B-GGUF:Q4_K_M --device cuda --host 0.0.0.0 --port 8000
```

**4. מהמקורות** (Rust יציב, מהדר C, Git; בניית CUDA זקוקה גם ל-CUDA Toolkit):

```sh
cargo build --release --locked -p fllm-engine --features rust-gpu --bin fllm-rs
```

`make test` מריץ את בדיקות Rust. ב-Windows ראה [docs/windows.md](../windows.md).

## מה הוא יודע

`serve` ו-`run` טוענים קבצי **GGUF** ישירות. גם **נקודת בדיקה** (safetensors או PyTorch) אינה
זקוקה לשלב ידני: תיקייה מקומית, קובץ, או מאגר Hugging Face עם משקלי safetensors או PyTorch
נקראים ישירות לפריסת הטנסורים של GGUF בזיכרון, מבלי לכתוב קובץ GGUF, והמשקלים המקוונטים שלהם
שומרים על הצורה הדחוסה. המטמון הוא `FLLM_CACHE`, אחרת `$HF_HOME/hub`; `fllm-rs list` ו-
`fllm-rs rm owner/repo` מנהלים אותו.

הטבלאות המלאות של פורמטים, ארכיטקטורות, API, קוונטיזציה וחומרה נמצאות ב-[README באנגלית](../../README.md)
ובדפים המקושרים; דף זה נותן את אותו תוכן בקיצור ומקשר לאותם מקורות. הקוד ו-`--help` קובעים כשדף
והתוכנית אינם מסכימים.

## סטטוס

fLLM צעיר. קרא את קטע הסטטוס באנגלית [סטטוס](../../README.md#status) למצב לפי חומרה ופורמט.

## מדידות

המספרים ניתנים רק עם כרטיס, מודל ותאריך. המספרים המפורסמים ושיטותיהם נמצאים ב-[README באנגלית](../../README.md#measurements)
וב-[docs/benchmarks.md](../benchmarks.md).

## תיעוד

הקוד ו-`--help` קובעים כשדף והתוכנית אינם מסכימים.

- [docs/user/localization.md](../user/localization.md): עשר שפות הממשק, הקטלוג, הגופנים ופריסת ימין-לשמאל
- [docs/getting-started.md](../getting-started.md): התקנה, קבלת משקלים, קוונטיזציה, הגשה, curl, צ\u05f3אט, הטמעות
- [docs/user/studio.md](../user/studio.md): הסטודיו ואפליקציית שולחן העבודה
- [docs/configuration.md](../configuration.md): כל דגל `serve` ומשתנה סביבה
- [docs/server-api.md](../server-api.md), [docs/api-compat.md](../api-compat.md): שדות ה-API וניביו

## בנייה מהמקורות

ראה למעלה, "התחלה מהירה" (4), ו-[docs/windows.md](../windows.md) ל-Windows. `make test` מריץ
את בדיקות Rust.

## תרומה ואבטחה

ראה [CONTRIBUTING.md](../../CONTRIBUTING.md) ו-[SECURITY.md](../../SECURITY.md).

## רישיון

Apache-2.0, ראה [LICENSE](../../LICENSE). קוד צד שלישי ורישיונות: [THIRD_PARTY.md](../../THIRD_PARTY.md).

דף זה מסכם את תוכן [ה-README באנגלית](../../README.md) בקיצור; במקרה של סתירה תקף הגרסה באנגלית
יחד עם הקוד ו-`--help`.

</div>
