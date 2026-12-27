# Studio: the browser app

The Studio is the app that ships inside `fllm-rs`: a chat, a model manager and the server settings in one page. It needs
nothing but the binary and a browser; the page and all its scripts are embedded and nothing is loaded from the internet.

```sh
fllm-rs studio --model owner/repo:Q4_K_M     # first start: pick a model once
fllm-rs studio                                # later starts reuse the last model and open the page
                                              # (with no model yet, the page opens and helps you pick one)
fllm-rs serve --model model.gguf              # the same page is served at / by every fllm-rs server
```

![The Studio in the dark theme with a model loaded and a new chat open](../img/studio-chat-dark.webp)

`studio` is `serve` plus two conveniences: it remembers the model it started with (and the one you switch to in the page) and opens the
page in your default browser (`--no-open` keeps it closed). All other `serve` options work unchanged.

## Chat

* The answer grows block by block while it streams: text you select, a code block you scrolled sideways and an image that has loaded
  stay as they are. Code blocks have *Wrap* and *Copy*, tables scroll inside the column, and the line under an answer shows tokens per
  second, the number of tokens, the time to the first token and the speed of reading the prompt (Settings, Appearance turns it off).
  *Stop* (the square button, or Esc) ends the answer at once and keeps what was written.
* Every chat is a tree. Editing one of your messages or regenerating an answer keeps the old version; switch between versions with the
  arrows under the message.
* Markdown with tables, lists and highlighted code, collapsible reasoning blocks, a context meter (the server's own token count after each answer; a `~` marks the estimate before the first one), and live tokens-per-second. With *Max tokens* on automatic the page sends no limit and the server lets the answer use what is left of the context window; a number you choose is cut to what fits (the request field `x_fllm_clamp_max_tokens`), while the API keeps rejecting an explicit `max_tokens` that does not fit.
* Attach images (for vision models), documents and text or code files by button, drag and drop or paste. A long paste becomes a file.
* **Documents.** Attach PDF (with a text layer), DOCX, XLSX, EPUB, HTML, CSV, Markdown, code and other text files by button, drag and
  drop or paste. The server reads them (`POST /api/studio/extract`, up to 50 MB; a scanned PDF without a text layer, an encrypted PDF
  and the old binary Office formats are refused with a message). A document that fits the model's context (about a third of it) goes
  into the message whole. A longer one is not stuffed in: it is cut into passages of about 500 tokens, the passages that match your
  question best (BM25 ranking in the browser, no embedding model) are added to the prompt with labels such as `[report.pdf, chunk 3/42]`,
  and a chip under your message ("Using 6 passages from report.pdf") shows them. Several documents can be in one chat; they stay in
  the chat and are searched for every later question until you remove them (the x on their chip). The extracted text is stored in the
  browser with the chat, at most 600,000 characters per document and 1,500,000 per chat; the page says so when a limit cuts a document.
* **Thinking.** The *Thinking* chip in the composer appears only when the loaded model can think, and offers what the model supports:
  a model with a thinking switch (Qwen3, Qwen3.5, GLM, Gemma 4, ...) steps through Off, Low, Medium and High on each click (Low and
  Medium make the server end the thinking after about 512 or 2048 tokens and let the model answer; High lets it think as long as it
  wants); a model that takes an effort (gpt-oss) offers Low, Medium and High; a model that always thinks (DeepSeek-R1 style) shows the
  chip greyed out; models without a thinking mode (Llama, Mistral, Gemma 3, ...) do not show it. The level is remembered per chat, and a
  new chat starts at the model's own default. With a model of another provider the chip sends the level as the reasoning effort.
* **Use the web.** Switch on *Use the web* in the composer and each question is searched on the web first. The first three results
  are read, their best passages are added to the prompt with their source numbers, and the sources are listed under the answer. This
  uses the web tools of the server (`/api/studio/web/search` and `/api/studio/web/fetch`); if they are missing or blocked, the page
  says so and answers without the web. The pages are fetched by the server, so the computer running fLLM needs internet access.
* **Allow web access.** Switch on *Allow web access* in the composer and the model is offered the tools `web_search` and `web_fetch`. It decides
  itself: current or unknown facts (news, prices, versions, a link you give) lead to a search; explanations, writing, code and small
  talk are answered directly without one. Each tool call shows as a small card ("Searched: ...", "Read: ..."), the results go back to the
  model, and the sources it cites as [n] are listed under the answer. At most 5 rounds of tool calls per answer, then one more answer
  without tools; Stop works at any point. Results are cut to a share of the context size, so small contexts get short results. A model
  that never calls tools simply answers; a server or chat template that refuses tools gets a plain request (a toast says so). The tools
  use the web routes of the server (`/api/studio/web/search` and `/api/studio/web/fetch`), which refuse private addresses; if they
  are missing or blocked the model is told and the card shows the error. The pages are fetched by the server, so the computer running
  fLLM needs internet access. Tool calls are constrained with `tool_call_grammar` unless *Thinking* is on (the grammar would switch
  thinking off).
* **Research.** Switch on *Research* in the composer for questions that need more than one page. The model plans 3 to 6 search queries,
  the pages found are read in parallel (at most 4 requests at a time; duplicate and junk results such as social media, PDFs and
  login pages are skipped), the best passages of each page are picked with the same BM25 ranking as for documents, and the model
  writes short notes per page. It then checks whether the notes answer the question and, if not, runs one more round of searches
  (at most 2 rounds; a line above the answer shows round, step and progress). The answer is a report with *Summary*, *Findings* and
  *Open questions*, citing sources as [1], [2], followed by a source list with title, link and date when the page shows one. Under
  the answer, the collapsible *Research log* lists the queries, every page with its notes, failures and the time spent. The notes
  never take more than about 60 % of the model's context: longer notes are condensed, then cut. The Stop button cancels every
  pending request. Research needs the web tools of the server; when they are missing or blocked, or nothing usable is found, the
  page says why and the model answers on its own. Small models make weaker plans and notes, so check important claims in the
  linked pages. Research is not used for messages with images; edited or regenerated messages get a normal answer.
* Presets store a system prompt together with sampling values. The sampling panel covers temperature, top-p/top-k/min-p, penalties,
* **Assistants.** The pill next to the model name picks an assistant: a name, icon and color, instructions (system prompt), default
  sampling values, an optional default model and up to four suggestions for an empty chat (editable; the chips on a new chat come from
  the assistant). A new chat starts with the chosen assistant. Assistants can be exported and imported as JSON. The older presets are
  migrated once into assistants with the same ids; the built-in ones are read-only (edit makes a copy).
* **Projects.** The *Projects* section of the sidebar groups chats. A project has instructions that are added to the system prompt of
  all its chats and a knowledge base: add PDF, Office, EPUB, HTML, text and code files to the project page (the server extracts the
  text as for chat documents). Every question in a chat of the project searches those documents together with the chat's own ones
  (BM25 in the browser), and the passages are shown as chips under your message. Only the extracted text is stored: at most 600,000
  characters per document, 2,000,000 per project and 3,500,000 for all projects; the page says so when a limit applies. Create, rename
  and delete projects in the sidebar, drag chats onto a project (or use *Move to a project* in the chat menu), and open the project
  page for its chats, instructions and files with sizes. Deleting a project keeps its chats.
* **System prompt.** Every chat starts with a default system prompt made by the page: the date and time (kept for 30 minutes so the
  server can reuse its cache), your language, concise answers by default, formatting rules, honesty about uncertainty, no invented
  sources, and how to use the tools that are on. It never mentions a tool that is not offered. It comes in a compact size (models under
  about 3.5 billion parameters or contexts under 12,288 tokens) and a full size, with a short adjustment for the model family (Qwen,
  Llama, Mistral, Gemma, gpt-oss, DeepSeek, Phi, SmolLM) that is read from the model name and chat template. It says that the model
  runs locally on your computer, except for models of an external provider. After it come, in this order: your personalization and
  memory, the instructions of the project, the instructions of the assistant. *Settings > Personalization > System prompt* shows the
  prompt as it is sent now and lets you add your own text or replace the default prompt (`{{date}}`, `{{time}}` and `{{language}}` are
  filled in); an assistant can do the same for itself in its editor. Titles of new chats use a separate, short prompt that never
  reveals the system prompt and works with thinking models.
  **Prompt length** (same card): the fixed part of a chat (this prompt and the tool schemas) is about 900 tokens in the full size, about 440 in the compact
  one and about 190 in the compact one without tools (the last two counted on the Qwen2.5 template of the test model). A model with recurrent layers (Qwen3.5, Mamba) reads it again at every turn, and on a slow reader that is the
  wait before the first word (66 tokens/s on an Intel iGPU: 14 s for "Hi"). The Studio remembers how fast each model read its last real
  prompt (a reply that processed at least 64 prompt tokens; the last two measurements are averaged); *The full prompt* is the default and nothing changes by itself; *Automatic* (your choice) switches to the compact
  prompt below 300 tokens/s and also stops offering the memory and chat-search tools below 120 tokens/s, *Always the short prompt* and
  *The full prompt* ignore the measurement. The same card says which size is in use and what it saves. Since the server keeps
  *state checkpoints* (below), only the first message of a conversation pays this wait; after that the model continues from the state it had
  at the end of the previous prompt.
* **State checkpoints for models with recurrent layers** (Settings > Engine > Speed and memory: *Remember the start of a conversation* and
  *Memory for those copies*; `FLLM_STATE_CACHE=auto|off|<size>`). A model with Gated DeltaNet, Mamba or RWKV layers folds its whole history
  into a small state and cannot point at old KV blocks like other models, so it read the whole conversation again on every message. The
  server now copies that state at the last full block of every prompt it has read (about 100 MB for a 9B model, kept in host memory, the
  oldest copy goes first when the limit of 1 GB is reached) and puts it back when a later prompt starts with exactly the same tokens: the
  next chat turn reads only its last partial block, the answer of the model and the new message. It is automatic (on by default) and
  manual (off, or a size in MB). A state cannot be cut back, so two prompts that share only a start would not share anything; for that
  case every chat request announces where its fixed start ends (the system prompt, the tool schemas, the opening of the first user turn) and a
  second copy is kept there: the first message of a new chat does not read the system prompt again either. The live numbers are
  on the same page; `GET /admin/prefix-cache` reports them under `state_checkpoints`.
* **Personalization and memory** (Settings > Personalization). *About me and how to answer* is put in front of the instructions of every
  chat (2,000 characters; switch it off for one chat in the chat menu). Memory holds short facts about you. The model manages it itself
  with a `memory` tool (add, update, remove, list): when it learns something durable (name, preferences, projects, constraints) a card
  "Saved to memory: ..." appears in the chat with an **Undo** button. It is told never to save trivia or secrets, and the page refuses
  texts that look like passwords, keys or card numbers, also when you type them. You can still start a message with "remember that ..."
  or press the bookmark under a message. Edit, delete or *Forget everything* in Settings. At most 3,000 characters (1,200 for compact
  prompts) go into a prompt, entries that were come back to first, then the newest. *Memory* can be switched off globally (Settings) and
  per chat (chat menu, which also stops the model from changing it). The memory lives in the browser and as a copy in `memory.json`
  next to `studio.json` (`GET`/`PUT /api/studio/memory`, this machine only); a browser with no stored personalization restores it from
  that copy. The *search_chats* tool lets the model look through the titles and text of your earlier chats when you refer to one; the
  page asks once per chat whether to allow it, and temporary chats are never searched.
* **Memory files of an older build.** The chat memory (above) is what the chat reads and writes. An older build's agent
  memory (`agent-memory.md` in the Studio folder, `.fllm/memory.md` of a folder) stays on disk unread: the coding agent
  that used it is removed (below).
* **Prompt library.** Save prompts with a title in Settings > Personalization, then type `/` in the message box to list them, filter by
  typing, and insert one with Enter or Tab.
* **Organizing chats.** The select button above the chat list allows bulk delete, move, archive and export. Drag a chat onto the
  "pin" target to pin it. Archived chats leave the main list (*Show archived* brings them back) and are still found by the search.
* The sampling panel covers temperature, top-p/top-k/min-p, penalties,
  mirostat, DRY, a seed and constrained output (JSON object, JSON schema, GBNF grammar, regular expression).
* Chats can be pinned, renamed, duplicated, exported (Markdown or JSON), imported and searched by title and content. New chats get a
  short title from the model (switch off in Settings).
* Chats are stored in the browser (`localStorage`) and never leave it.
* **Artifacts.** A code block of `html`, `svg`, `markdown` or `csv` has a *Preview* button that opens a side panel next to the chat
  with the tabs *Preview* and *Code*, and the actions Reload, Copy, Download (as a file) and Larger (a large view). HTML and SVG run
  in a sandboxed frame (`sandbox="allow-scripts"`, no same-origin access, and a policy that forbids every network request), so a
  page can use scripts and styles but cannot reach the Studio, the server or the internet. Markdown and CSV are rendered as a document
  and a table (first 500 rows). An artifact is versioned: when a later answer contains a block of the same kind, it becomes the next
  version of that artifact (version switcher in the panel header; the panel jumps to the new version when the answer ends). Give a block
  a title in its info string, for example ```` ```html title="Todo app" ````, to keep several artifacts apart: blocks with the same title
  are versions of each other, and a titled block of any language (also `python`) gets an *Open* button.
* **Run JavaScript.** A `javascript` block has a *Run* button. The code runs in a Web Worker with no page access and no network
  (`fetch`, `XMLHttpRequest`, `WebSocket` and `importScripts` throw). The output of `console`, the final value and errors appear under the
  block. It stops after 5 seconds or with the *Stop* button; top-level `await` and `return` work. The worker is served by the Studio
  itself at `/studio/runner.js` with its own policy (it may evaluate code but can connect to nothing).
* **Message actions.** Under an answer: copy (as visible text), copy as Markdown, read aloud (shown when a speech add-on provides
  `window.fllmSpeak`), thumbs up or down with an optional note (stored with the chat and part of its JSON and Markdown export),
  regenerate, delete. When an answer stopped at the token limit, *Continue* asks the model to go on and appends to the same message.
* **Response style.** The *Style* button in the composer (Default, Concise, Explanatory, Formal, Casual) adds one short instruction to
  the system prompt of that chat.
* **Rewind.** Every message has a rewind button (the clock): the conversation ends at that message. Nothing is deleted —
  the messages below stay attached to the node and are only detached from the visible path, so the notice's *Undo* brings
  them back, and a reload keeps the state.
* **Temporary chat.** The ghost button in the header starts a chat that is never saved: it is kept out of the chat list and of
  `localStorage`, a banner says so, and it is gone when you close it, open another chat or reload the page.
* **Math and tables.** `$...$`, `$$...$$`, `\(...\)` and `\[...\]` are typeset by a small built-in renderer (fractions, powers,
  subscripts, greek letters, roots, sums, integrals and common symbols). Anything it does not understand (matrices, for example) is
  shown as source text in a chip. Wide tables scroll sideways instead of overflowing.

## Everyday features

* **Welcome tour.** On the first start (once the page knows your hardware) a short tour explains what fLLM is, shows your computer and
  the memory a model can use, points to the suggested models and gives three tips. Skip it any time; Settings, General, *Show the
  welcome tour* brings it back.
* **Keyboard shortcuts.** Press `?` (outside a text field) or Ctrl/Cmd+`/` for the list. New chat, search, focus the message field,
  show or hide the sidebar, stop, go to Chat, Code or Models, open Settings, next and previous chat, and regenerate have keys that you
  can change: choose *Change* and press the new keys. A key that is already in use, or that would disturb typing, is refused with a
  message. The choices are kept in the browser. Ctrl becomes Cmd on macOS.
* **Dictation.** The microphone button in the message field fills it with what you say, live. It uses the speech recognition of the
  browser (`webkitSpeechRecognition`), so the audio may go to the speech service of the browser's maker; fLLM never receives or
  stores audio. Where the browser or the desktop app's web view has no speech recognition the button is hidden, and Settings, Voice
  and alerts says so. The language defaults to the browser language and can be changed there.
* **Reading aloud.** Uses the speech synthesis of the browser. Settings, Voice and alerts has the voice, speed and pitch, a button to
  try them, and *Read answers automatically*. Markdown marks and code blocks are not spoken; long text is read in pieces. A stop
  button appears next to the microphone while it speaks (Esc stops it too). Other parts of the page can call
  `window.fllmSpeak(text)` and `window.fllmStopSpeaking()`.
* **Alerts.** When an answer that took more than 20 seconds, or a Code agent run, finishes while the window is not in front, a system
  notification is shown (the browser asks for permission once) and, if switched on, a short tone is played. Both are optional in
  Settings, Voice and alerts.

## The coding agent: removed

The Studio no longer has a coding agent: the Code page with its folder tools, sub-agents, hooks, review, worktrees,
terminals, sandboxes and plugins is gone, and so are `fllm-rs agent`, `fllm-rs gateway` and the `/api/studio/agent/*`
routes. For programming with an agent, use [PrimeCortex](https://github.com/Marco-Lu2508/PrimeCortex) or another agent
(Claude Code, Codex, OpenCode) with fLLM as its server at `http://127.0.0.1:8000/v1` (see
[Coding with fLLM](coding.md)). Sessions the Code page saved stay as files; nothing reads them any more. What stayed:
the chat with pictures, documents and RAG, web search and research, MCP servers and tools in the chat, scheduled chat
tasks, skills as ordinary folders, and the APIs other programs use (`/v1/chat/completions`, `/v1/responses` with tools,
`/v1/messages`, `/infill`, realtime).

## Models

![The Models page on the first start: the computer, the models that fit and one button each](../img/studio-first-run-models.webp)

The model menu in the header (the button with the model name) lists the loaded model and the downloaded ones; a click on a
downloaded model asks the same question as *Load* on this page and restarts the server with it.

![The model menu with the loaded model and a downloaded one](../img/studio-model-menu.webp)

Shows the loaded model, downloaded models and suggestions. Search Hugging Face (GGUF repositories, most downloaded first), look at the
files with a hint whether they fit into the free memory, and download with a progress bar. **Load** restarts the server with another
model: the page asks first, the server starts a new process with the same options and the new model, and the page reloads when it is
back. This needs the server to run in a terminal or service you can restart; the new process takes over the port.

If the model that should load cannot be used (an architecture fLLM does not support yet, a damaged file, not enough memory), the Studio
still opens on the Models page and shows the reason; the model is forgotten so that the next start does not fail the same way. A model
is also checked before the server is restarted with it.

**Load options.** *Load* opens a dialog with an *Advanced* section: context length, layers on the graphics card (a number or
`all`), processor threads, the memory type of the conversation (f16, q8_0, q4_0, ...) and how many chats are answered at once.
Everything left on *auto* is chosen by the server. The choices are remembered per model file and shown on the loaded-model card.
*Speculative decoding* (guessing ahead to answer faster, a start option of the server, so it is chosen here and not per chat) can be off, *prompt lookup* (no extra model; guesses from the text of the conversation, good for code edits, summaries and quoted text), *draft model* (pick a smaller downloaded model of the same family) or *multi-token prediction* (only models that have the heads, on the processor or a CUDA graphics card). The answers are the same as without it, only the speed changes, and it can also be slower when the guesses are rarely right. Models with recurrent layers (for example Qwen3.5 or Mamba) can use prompt lookup and a draft model, but not multi-token prediction. The choice is remembered per model.
The load dialog starts with the facts of the model. **Multi-token prediction** (MTP) uses prediction heads that are part of the model files
(Qwen3-Next style `mtp.*`, DeepSeek and GLM `nextn` layers; there is no separate file to add). For a GGUF file fLLM looks for the
`nextn` tensors; for a Hugging Face folder it reads `num_nextn_predict_layers` / `num_mtp_layers` from `config.json` and the weight index. If
the heads are there, *Use the prediction heads* switches the option on; if not, the dialog says so and the option is disabled instead of
failing later. A model whose architecture keeps a running state (Qwen3.5, Mamba and the other recurrent families) cannot use this mode,
and the dialog gives that reason; prompt lookup and a draft model still work for it. Several families ship heads that fLLM does not import yet (see `docs/model-coverage.md`), so a checkpoint
whose config names heads can still be refused at the restart. MTP runs on the processor and on CUDA only.
Combinations that cannot work (for example q4_0 conversation memory on a Vulkan, DirectX 12 or Metal device, or GPU layers while
running on the processor) are refused with a message. There is no switch for prefix caching: the engine has no such option, so none is offered.

**Unload.** *Unload* on the loaded-model card restarts the server on the same port without a model, keeping all other options.
*Settings > Models* has "Unload the model when idle" (minutes without a request; 0 never); the next *Load* works as usual. Chat and
Code ask you to load a model while none is loaded.

**Downloads.** Downloads are queued: one runs, the others wait. Each can be paused, resumed or cancelled; the finished part stays on
disk, so a later download continues where it stopped. The list shows speed and time left and is kept by the server, so it is the
same after a page reload (but not after the server restarts). *Settings > Models* sets the models folder for new downloads
(models that are already downloaded stay where they are).

**Choose a model.** *Choose a model…* on the start screen and *Choose…* in the *Add a model* card of the Models page open one dialog
for everything fLLM can load: a **.gguf** file (the first part of a split file is enough; if you pick another part, the set is loaded from
part 1), a **folder in the Hugging Face layout** (`config.json`, the tokenizer files and one or more `.safetensors` files, also sharded
with an index; unquantized, AWQ, GPTQ, FP8, NVFP4, bitsandbytes, MLX, EXL2 and EXL3 checkpoints), a single `.safetensors` or `config.json`
file of such a folder (the whole folder is used), or a **Hugging Face name** such as `owner/name` or `owner/name:Q4_K_M` typed or pasted.
Before anything is loaded the dialog says what it found: format, size, architecture, quantization, context length, whether it fits into the
free memory and whether it has multi-token prediction heads. When the choice is not a model it says why and what to do: a folder without
`config.json`, weights without a tokenizer, a split file with a missing part, a vision projector (`mmproj`), a file that does not start with the GGUF
header, a repository without GGUF files or weights, an unsupported architecture. A folder with several models or models in sub-folders lists
them to pick from. *Add to my models* keeps the path on the list (the files stay where they are; *Remove* only takes them off the list),
*Load* goes on to the load options, and a Hugging Face name offers *Download and load*.

**Browse.** *Choose a file ...* and *Choose a folder ...* open the file or folder dialog of the operating system on the machine that
runs fLLM (PowerShell on Windows, `osascript` on macOS, `zenity` or `kdialog` on Linux; the file dialog offers `.gguf`, `.safetensors`
and `.json`). When the page is in a browser and that dialog is on another screen, or no dialog program exists, *Look through folders*
lists the folders of the computer inside the page (start places such as Home and Downloads, the drives, a mark on model folders); the
route behind it (`GET /api/studio/fs/browse`) and the check (`POST /api/studio/models/inspect`) answer requests from the same
machine only. Typing or pasting the path always works.

**Model details.** The file list of a Hugging Face repository shows the start of the model card, the quantization of each file, its
size and whether it should fit into the free memory, with the files that fit first.

**Your own models.** The *Add a model* card takes a .gguf file, a folder of .gguf files or a Hugging Face model folder, checks it as described under *Choose a model* and lists it among the models on the computer. The files stay where they are.

**Hugging Face account.** Private and gated models need an access token: paste one (read access is enough) into the Hugging Face card
of the Models page. It is checked with Hugging Face and kept in the same file the Hugging Face tools use (`~/.cache/huggingface/token`),
so downloads from the page, `fllm-rs pull` and `fllm-rs run` all use it. A `HF_TOKEN` variable wins over the saved token.

**Is the card doing the work?** When part of the model runs on the CPU although a graphics card was chosen, the footer, Settings, Hardware and the Models page show an amber notice with the reason. *Test this GPU* on a device card runs a few seconds of real work on the card and on the processor and shows one line: `OK (12 times faster than the CPU)` or `FALLS BACK: ...` (the same check as `fllm-rs doctor --gpu`; [troubleshooting](troubleshooting.md#the-model-is-in-the-gpu-memory-but-runs-on-the-cpu)).

**NPU (experimental).** If your computer has an Intel NPU, Settings, Hardware shows an NPU card. When the NPU is found but its runtime (OpenVINO,
a download of about 60 to 85 MB from the official Python package host, checked against a fixed checksum) is missing, the card has an **Install the runtime**
button with a progress bar and a Cancel button, and **Remove the runtime** takes it away again. Once the card says *Ready*, the load dialog of the
Models page (Advanced, *Run on*) lists the NPU. Be aware: it is experimental and was measured on one Core Ultra 5 235U only; it makes reading long prompts about twice as fast as the processor alone (not faster than the integrated graphics), does nothing for the answer, keeps a converted copy of the weights in memory and only dense models are accelerated. The card shows a status line while it works (calls, models compiled and still compiling, memory held); [intel-npu.md](intel-npu.md) has the details. The automatic choice never uses the NPU. If the NPU cannot
take a model, the model runs on the processor and the card shows why. AMD and Qualcomm NPUs are shown as *detected, not supported yet*.

**Updates.** The Studio asks GitHub for a newer release once per start and says so on the Models page, with the link to the release. Its
*download the installer* button looks for a Windows setup program or a Linux AppImage/`.deb`, which releases since 0.2.3 no longer have (the
desktop app became a native program), so it offers none: download the new archive from the release page, or let the desktop app update itself
([desktop.md](desktop.md)).

## Create Studio, Conversion & Tuning

- **Create Studio (`Image` / `Video` / `Arena` / `Data Recipes`):** Generate images with `/v1/images/generations` from a diffusers directory, a single `.safetensors` (ComfyUI/BFL/FP8/scaled FP8), or a `.gguf` file (`Tongyi-MAI/Z-Image-Turbo`, `FLUX.1-schnell`, `FLUX.1-dev`; local path, `owner/repo:path/to/file`, or `hf://owner/repo/path/to/file`), with optional `text_encoder`, `text_encoder_2`, `vae` (`ae.safetensors`), and `loras` (`diffusers`/`ComfyUI`/`kohya` `.safetensors` with strength, never mutating base weights). **Step cache** skips steps in which little changes (a threshold such as 0.1, for 20 steps and more; the picture changes slightly). Missing encoders/VAE use verified ungated defaults and the response lists exact `files_used`, `cpu_fallbacks`, and `seed`. There is no built-in formula fallback. **Video** generation is not supported yet (the v0.2.5 placeholder renderer was removed; `/v1/videos/generations` returns HTTP 501). Compare any local or configured cloud models side by side in the **Arena** (supporting blind A/B mode, Markdown rendering, and TTFT/prefill/decode speed metrics); and build **Data Recipes** (ChatML, Alpaca, ShareGPT) directly from pasted Q&A, TAB pairs, or extracted `.pdf`/`.docx`/`.xlsx`/`.epub`/`.html`/text files with saved dataset preview and management under `~/.fllm/datasets/` (`/api/studio/tune/recipe`, `/api/studio/tune/datasets`).
- **Auto-Tune & Convert/Quantize (`Models`):** Inside the load options dialog, **Auto-Tune for Hardware** (`POST /api/studio/models/autotune`) derives recommended context length, GPU layers, KV cache quantization, direct load, and speculative decoding defaults from detected VRAM/RAM/model architecture. The **Convert & Quantize** card (`POST /api/studio/models/convert`) converts Hugging Face or Safetensors checkpoints and requantizes existing GGUF models directly to quantized `.gguf` files with live progress telemetry.
- **Engine StateTier & Sampler Controls:** **Settings > Engine** exposes `StateTier` recurrent state compression (`FLLM_STATE_TIER`, off by default because it can change answers) alongside live compression ratio and hit counters. The **Chat** sampler popover additionally exposes request priority (`X-Vllm-Priority`), `typical_p`, `min_tokens`, `ignore_eos`, prompt truncation (`truncate_prompt_tokens` / `truncation_side`), streaming usage stats (`continuous_usage_stats`), and `/v1/chat/completions/render` + `chat_template_kwargs` template inspection.

## Settings

The search box above the list of pages finds a setting by what it says (type "speed" and the pages that mention it stay in the list,
best match first; Enter opens the first one and marks the row). On a phone the list is a row of tabs.

![Searching the settings for "speed"](../img/studio-settings-search.webp)

Grouped as General, Appearance, Models (models folder, idle unload), Hardware (every physical device once, with a memory bar and the driver interface that runs the model marked, the other interfaces of the same chip folded under it, the NPU card, a speed test of the loaded model, processor
feature limit, memory speed, a processor check), Server and API (address, request limits, API keys that fLLM makes for you and shows once, a tester), Logs (the latest
server messages with refresh and copy), Usage and cost (tokens per model counted in this browser, with the prices you enter),
and under More: model details, text tools and ready-made examples for connecting Claude Code,
the OpenAI libraries and curl.

**Usage and cost.** Every answer returns its token counts; the page adds them per model and keeps them in the browser
(Settings, *Usage and cost*). A local model costs nothing and needs no entry.
For a model behind a provider, add a price row — a pattern matched against the model name (the longest wins, `*` matches any
tail, for example `gpt-6*`), dollars per million input and output tokens, and an optional note. Models without a row show
tokens only: no dollar amount is invented. The rows live in `prices.json`; `GET`/`POST /api/studio/prices` are the routes.

## Tools (MCP)

Settings has a Tools (MCP) page for Model Context Protocol servers: programs that offer tools (files, search, databases, ...) over their
standard input and output. Add a server with a name, a command (for example `npx`), arguments (one per line) and optional environment
variables. Each server shows its state (starting, ready, or failed with the reason), its tools and its last error output; you can restart,
edit or remove it. The list is saved in `mcp.json` next to `studio.json` in the common format
`{"mcpServers": {"name": {"command": "npx", "args": ["-y", "pkg"], "env": {"KEY": "value"}}}}`, so a file from another MCP client works as is.
Edits to the file are picked up the next time the page or the API reads it. An optional `"timeout_seconds"` per server sets the limit for
one tool call (default 60). A server that stops is started again on the next call, with a growing pause after repeated failures.

**Remote servers.** A server can also be reached over HTTP (MCP "Streamable HTTP") instead of being started as a program:
fill the *URL* field and leave the command empty. One POST per message; the answer arrives as JSON or as an event stream, and
the `Mcp-Session-Id` the server hands out is sent with every later request. Extra headers go in the same form
(`NAME=value` per line); a value may reference an environment variable as `${NAME}`, so a token does not have to be written
into `mcp.json`. In the file that is `{"mcpServers": {"name": {"url": "https://...", "headers": {"Authorization": "Bearer ${MY_TOKEN}"}}}}`.
A URL is refused unless it starts with `http://` or `https://`.

**Warning:** an MCP server runs on this computer with your user rights. Only add servers you trust. Saved environment variable values are
never sent back to the page.

API: `GET /api/studio/mcp/servers`, `POST` and `DELETE /api/studio/mcp/servers`, `POST /api/studio/mcp/restart`,
`GET /api/studio/mcp/tools` (`{tools: [{server, name, description, input_schema}]}`) and `POST /api/studio/mcp/call`
(`{server, name, arguments}` gives `{content, is_error}`). Everything except the two GET routes is administration (see below).

## Buttons and controls

One set of controls is used on every page. *Primary* (accent fill) is the one main action of a card or dialog; everything else is neutral (*secondary*, with a border) or *ghost* (no fill, for quiet actions in rows); *destructive* has a danger fill. Buttons are 34, 30 or 26 px high with the same radius, hover changes the fill by one step (nothing glows), keyboard focus draws a 2 px ring, and selects, text fields and switches share the same height, radius and focus. The rules live at the end of `theme.css`.

**Dialogs.** Every dialog (load options, choose a model, assistants, projects, shortcuts, the welcome tour, confirmations and the rest) is one
box: at most the height of the window minus 16 pixels at the top and bottom, its content scrolls inside, and its buttons stay at the bottom edge,
so *OK* and *Load* are always reachable on a 1366 x 768 screen, at 125 or 150 percent Windows scaling and on a phone. The dark area around the box
scrolls as a second safety. Escape closes a dialog, Tab and Shift+Tab stay inside it, focus goes into it when it opens and back to where it was when it
closes. The rules are in `chat.css` (`.dialog`, `.dialog-actions`) and `style.css` (`.modal-backdrop`), and `tests/dialogs.test.js` fails when a
dialog is added without them. The desktop window opens at 1180 x 760, cannot be made smaller than 640 x 460 and is shrunk to fit when a remembered size is
larger than the screen.

## Model providers

Settings has a Model providers page for models that do not run on this computer: cloud services and other servers. A provider is an
OpenAI-compatible address (OpenAI, OpenRouter, Groq, Together, Mistral, the Google Gemini OpenAI-compatible endpoint, LM Studio, vLLM and
many more), Anthropic, or an Ollama server. The templates are grouped: *Cloud APIs* (OpenAI, Anthropic, Google Gemini, Mistral, DeepSeek, Groq, OpenRouter, Together AI, Fireworks AI, Cerebras, xAI, Ollama Cloud and any other OpenAI-compatible address) and, folded away as optional, *Other servers on your network* (Ollama, LM Studio, vLLM and llama.cpp servers that you run yourself; fLLM needs none of them). A template fills in the address only; the key field links to the page where that service hands out keys. Enter the key and press
Test connection: fLLM lists the models of the provider and tells you plainly what went wrong (for example "the key was not accepted"). Providers can be
switched off, edited, refreshed and removed. Their models appear in the model menu of the header after the local ones, as
"Provider · model". Choosing one sends that conversation to the provider; streaming, the stop button and the token meter work as usual.
Settings of the local engine (top-k, min-p, mirostat, DRY, grammars, speculative decoding) are not sent to other services, and the context
meter shows tokens used without a limit. Anthropic requests are translated to the Messages API and the answers back to the OpenAI format
(text, tool calls, images and token usage).

The list is saved in `providers.json` next to `studio.json`: `{"providers": [{"id", "name", "kind", "base_url", "api_key", "enabled",
"local", "models"}]}` with `kind` one of `openai`, `anthropic` or `ollama`. A server that runs on this computer or on your network
(Ollama, LM Studio, vLLM) needs "This server runs on this computer or network" (`"local": true`); without it addresses on this computer, in
private networks and other internal ranges are refused, and redirects are never followed. A saved key is dropped when the address of a
provider is changed to another host without entering the key again.

**Security:** keys stay on this computer, in `providers.json` (readable only by your user on Linux and macOS). The page never sees them: every
route returns `has_key` instead of the key, and the chat route adds the key when it passes your request on. Keys are not written to logs and
are removed from error messages. Everything you type in a chat with such a model is sent to that service; read its privacy terms. All
provider routes work only from this machine, even when an API key is configured.

API: `GET`, `POST` and `DELETE /api/studio/providers`, `POST /api/studio/providers/test`, `GET /api/studio/providers/models[?refresh=1]`
(`{models: [{provider, provider_name, kind, local, id}], errors}`) and `POST /api/studio/providers/chat` (`{provider, request}` with an
OpenAI chat-completions body; answers like `/v1/chat/completions`, as JSON or as an event stream).

## Skills, scheduled tasks and search of past chats

Settings has a "Skills and schedules" page. Details and the page API are in `docs/changes/personal-agent.md`.

**Skills.** A skill is a saved procedure: a Markdown file `<name>/SKILL.md` with a front matter (`name`, `description`, `when`) and the
steps. Your own skills are kept in the `skills` folder next to `studio.json`; the skills of a project in `<project>/.fllm/skills/`. The page
lists, edits and deletes them. The model can read them with the `skill` tool and, after a task worth repeating, propose a new one that you
approve before it is saved.

**Skill improvements.** The same page has a card *Skill improvements*. With *Learn from my sessions* on (the default), each use of a skill leaves a line
in `learn/skills/<name>/usage.jsonl` of the Studio folder (finished or failed, checks passed, retries, your thumbs). After a failure, a thumb down, many retries or five uses since the last revision,
the loaded model revises the skill itself; the draft is applied only after a second call of the model confirmed that it still does the same job, the previous text is kept as a version, and a bad use among
the next two puts it back. The card shows the numbers, the changes the agent made (with the diff and an Undo), and a version list with *Roll back*. *Improve now* asks for a revision at once,
*Consolidate now* does it for all skills that are due and removes repeated memory entries. From the terminal: `fllm-rs skills usage|improve|history|rollback`, `fllm-rs learn log|undo`.

**Scheduled tasks.** A task runs a prompt on a schedule (`every 30 minutes`, `hourly`, `daily at 08:30`, `weekdays at 09:00`,
`weekly on mon,thu at 18:00`, or a cron line) in local time, either as a chat answer or as an agent run in a folder that may only read,
search and look things up on the web. The last 20 results of each task are kept in the page. **Tasks run only while the app is running
with a model loaded**; runs missed while it was closed are not made up. A task never runs twice at once. "Run now" starts one at once, and
a task can ask for a desktop notification while a page is open.

**Search of past chats.** Chats and code sessions are searched by their words. A plain-text copy is kept in `sessions.jsonl` next to
`studio.json`, so they can be found after the browser storage was cleared; it can be switched off and deleted in the same page.
Temporary chats are never copied.

A task can also send its result to a webhook, a ntfy topic or a Telegram chat (*Also send the result to*).

A task of the kind *Consolidate memory and skills* (not there until you add it, for example `daily at 03:00`) runs that consolidation on the clock; it
needs no prompt of its own and its changes are logged like the rest.

These routes (`/api/studio/skills`, `/api/studio/sessions/*`, `/api/studio/schedule*`, `/api/studio/learn*`) work only from this machine, reads included.

## Document search with an embeddings server

Documents are cut into passages and ranked by keyword (BM25) in the browser. Settings > *Search* can point at an
embeddings server (`fllm-rs serve --encoder <model>`, or any OpenAI-compatible `/v1/embeddings`); then the ranking is
hybrid: 60 % keyword and 40 % cosine, and a passage is also found when the question uses another word for the same thing
(cosine has to reach 0.3 to count as a hit on its own). The vectors are computed once per chat and kept with the index;
the *Test* button shows how many numbers an embedding has and how close two sentences are. Without an address the search
stays keyword-only and says so — the chat server itself does not embed. The setting lives in `embeddings.json` next to
`studio.json`; routes `GET`/`POST /api/studio/embeddings` and `POST /api/studio/embed`.

## Sandbox and turbo

Settings > *Runtime* decides how freely the app may work, and the choice is kept in `runtime.json`:

- **sandbox** — `workspace` (system read-only, workspace writable, private `/tmp`, own PID namespace), `strict` (also no
  network) or `off` (a plain shell). On Linux it needs `bwrap`; Windows (low-integrity token in a job object, no `strict`) and
  macOS (Seatbelt) are implemented but not yet verified on real machines and default to `off`. Without a working mechanism the
  command runs unwrapped and the page lists what is enforced, what is not and why instead of pretending. `FLLM_SANDBOX` in the
  service file wins over the page.
- **turbo** — no permission questions at all: every tool call runs, deny rules and the sandbox included. It is a loud red
  switch with a confirmation, it stays off until somebody turns it on, and `/turbo on|off` does the same from the agent.
  `/sandbox off|workspace|strict` shows or sets the mode.

The agent reads both from the server (`GET /api/studio/runtime`), so page and process cannot disagree.

## Computer use and the browser: removed

fLLM no longer drives a browser or your screen and keyboard. The agent's controlled browser, computer use with its
Settings > Runtime switch, the browser panel and their routes (`/api/studio/agent/browser`, `/api/studio/agent/computer`)
are gone; an old `runtime.json` with their keys still loads and the keys are ignored. For browser and computer work use
[PrimeCortex](https://github.com/Marco-Lu2508/PrimeCortex) or another agent with fLLM as its server
(`http://127.0.0.1:8000/v1`). Plain web reading stays: the agent's `web_fetch` and `web_search` tools are ordinary HTTP
requests that refuse private addresses and need no browser, and the chat's own web search never used one.

## Web search that needs no server

Two engines work the moment the app starts: DuckDuckGo over its HTML endpoint and Wikipedia over its public API — no key, no
instance, nothing to host. Settings > *Search* holds the list; a SearXNG instance or a Brave key can be added, and every
engine is asked on each search, with the results merged by URL. The answer says per engine what happened (`DuckDuckGo: 8
hit(s)`, `SearXNG: HTTP 403`), so a blocked engine never looks like "nothing found" — DuckDuckGo, for one, asks for a
captcha on datacenter addresses. The *Test a search* button runs one real query. The engine list lives in `search.json`,
the routes are `GET`/`POST /api/studio/search/engines` and `POST /api/studio/search`.

## Skills that come with the app

Settings > *Skills* has a library of six skills inside the binary (commit message, code review, debugging, tests first, SQL,
release notes). One click writes one into your skills folder as a normal file you can edit. *Import from URL* fetches any
`SKILL.md` over http(s) — a raw GitHub link, for example — and stores it under its front-matter name.

## MCP resources

Besides tools, an MCP server can publish resources (files, records, documents it owns). The MCP page has a *Resources*
button per server that lists them with their uri and reads one on click; the model has the `mcp_resource` tool for the
same thing: only `server` lists the resources, `server` plus `uri` reads one. A server that does not support resources is
not an error — it simply has none. Routes: `POST /api/studio/mcp/resources` and `POST /api/studio/mcp/resource`.

## The command palette

Ctrl+K (Cmd+K on a Mac) opens one list for everything: commands (new chat, regenerate, export the chat, switch the theme, open Models or
Settings, keyboard shortcuts, the welcome tour; their keys are shown on the right), your chats (by title, and by words inside them) and
every page of the settings. Type to narrow the list, Up and Down move, Enter runs the highlighted entry, Esc closes. Letters you type
need to start a word or sit close together ("kbd" finds "Keyboard shortcuts"), so the list does not fill up with chance matches.

![The command palette searching for "hard"](../img/studio-palette.webp)

## The first start

![The chat without a model: one button downloads the model that suits this computer](../img/studio-first-run.webp)

Install, open, and the chat screen says what is missing instead of showing an empty box: *No model loaded*. If a model is already on
this computer, the one button is *Load <name>* (the model used last, else the recommended one when it is on disk, else the largest
that fits the free memory), with the other models it found listed under it. fLLM looks in its own models folder (also for a GGUF put
straight into it), the Downloads folder, a `models` folder in your home folder, LM Studio, llama.cpp and GPT4All folders and the
models pulled by Ollama; it only reads them, the files stay where they are, and *Choose a file ...* picks a GGUF from anywhere. Only
when nothing usable exists the button is *Download and start* — for the model the hub recommends for this machine (name, quantization and size are on the
button, and it says when the file may not fit into the free memory); a recommended model that is on disk is never offered as a download. The download runs with progress, speed and an ETA,
can be paused and resumed, and loads the model when it is done. The Models page does the same with the whole catalog,
Hugging Face search and a field for a GGUF that is already on disk. Nothing has to be typed in a terminal, and nothing is
downloaded without a click.

## The look

The theme follows the light or dark setting of your system until you pick one (Settings, Appearance); the page does not flash the other
theme while it loads. Below 760 px the sidebar is a drawer over the page (it closes after you choose something or tap the dimmed
page), the composer shows its options as icons, and the settings pages are a row of tabs. Buttons and rows are at least 36 px high on
touch screens. All text pairs meet the 4.5:1 contrast of WCAG AA (checked on the chat, Models and Settings pages in both themes), the
sidebar chats are reachable with Tab and open with Enter, and every control shows a focus ring.

![The Studio in the light theme](../img/studio-chat-light.webp)

![On a phone: the chat, the sidebar drawer and the settings](../img/studio-phone-chat.webp)
![](../img/studio-phone-drawer.webp)
![](../img/studio-phone-settings.webp)

`webui/theme.css` (v2) and `webui/refine.css` (v3, “calm native”) are the design system and are loaded after the older sheets, so
they refine them without a rewrite; `design-system/fllm-studio/MASTER.md` in the repository is the source of truth. One accent
colour per personality (**copper** by default — the colour of the material, since this is a Rust engine — with seven
alternatives in the accent picker; green is kept for “ok” states only). The structure follows platform design guidelines: neutrals from the system gray ramp (secondary text at least 4.5:1 in both themes), one flat translucent sidebar
(selection is a tint inside a rounded row), a toolbar that is a material with a hairline, 30-pixel controls with 8-pixel
radii, one filled action per view (in a list only the recommended row, the others are tinted), grouped cards with straight
hairlines between rows, a 780-pixel reading column shared by messages, composer and start screen, sheets and popovers that
arrive with a short spring, and press feedback that starts on pointer down. Every material has an answer for
`prefers-reduced-transparency` (solid), `prefers-contrast: more` (stronger lines and text) and `forced-colors`, and all motion
stops under `prefers-reduced-motion`. Deliberate deviations from “looks like macOS”: the copper accent instead of system blue,
the composer keeps its own shape, and shortcuts read Ctrl on Windows and Linux. The older choices stay: no uppercase eyebrows,
no dotted meta strings, mono only for numbers and code.

## The desktop app

The Tauri app in `desktop/` starts `fllm-rs studio` on a free port and shows that page in **its own window** — no
browser, no address bar, no tab; the window is a webview of the running server, the way VS Code, Slack or Discord are built.
It passes `--no-open` and removes `FLLM_OPEN_BROWSER` from the server's environment, so a browser cannot open even if the
variable is set globally. The tray menu only handles the server and the window: *Open fLLM* brings the window forward,
*Restart server* restarts it, *Open log folder*, *Quit*.

If the engine does not start, the window says so with two buttons, *Restart the engine* and *Open the log folder*. A link in the
page to another site opens in your default browser; the window stays on the Studio. [docs/user/desktop.md](desktop.md) has the rest.

The command line version is separate: `fllm-rs studio` opens your browser once (for people who downloaded only the binary
or run it in Docker) and `fllm-rs studio --no-open` does not; `fllm-rs serve` opens nothing at all.

## Where fLLM keeps its files

fLLM has its own folder (Settings > Models shows the path): `%LOCALAPPDATA%LLM` on Windows, `~/Library/Application Support/fLLM` on macOS and
`~/.local/share/fllm` elsewhere (`$XDG_DATA_HOME/fllm`). It holds the settings (`studio.json`), `plugins/`, `agents/`, `hooks.json`, notes and prices, and for the agent's browser `browser.json` and the profile folder `browser-profile/`.
`FLLM_HOME` puts it somewhere else. Earlier versions kept these files inside the Hugging Face cache (`~/.cache/huggingface/fllm`); the first start of
a newer version moves them into the new folder.

Downloaded models stay in the Hugging Face cache (`~/.cache/huggingface/hub`) when it exists, so a model downloaded by another tool is not downloaded again;
on a computer without one they go to `models/` inside fLLM's folder. Settings > Models can choose any other folder, and `FLLM_MODELS_DIR` / `FLLM_CACHE` do the
same for a single run. The GPU tuning results and the compiled shaders are caches and stay in the cache folder of the system (`~/.cache/fllm`, `%LOCALAPPDATA%llm`).

## Who may change things

Keys made on the Settings page are random (the server makes them, you never type one), shown once and kept only as a SHA-256 digest in `api-keys.json` next to `studio.json`, so they survive a restart (`FLLM_KEY_STORE=off` keeps them in memory). Reading (status, hardware, models) is open like the rest of the API. Changing the server through `/api/studio/*` (settings, model downloads, loading and
deletions, updates, API keys, the engine options) needs, when API keys are in use, a key with the **admin right** (Settings > Server and API: tick
"Admin"; keys given with `--api-key` have it). A key made for chatting cannot do any of that, so one user cannot change what everybody else uses. Without
keys the changes are accepted only from the same machine, from the page of this server, addressed by `localhost` or an IP address. Other websites in your
browser cannot use them. Everything that runs commands or reads files on the server (agent tools, hooks, plugins, MCP servers, providers, the runtime
switch, the engine options) stays on the machine itself, with or without a key.

## Docker and Kubernetes

The page works in a container the same way. Two things differ:

- **Settings are kept in a volume.** The images set `FLLM_HOME=/home/fllm/.cache/fllm` and the Compose files mount a volume there (`fllm-data`; the GPU files keep the whole `~/.cache`). Without a volume the
  options saved on the page are gone when the container is removed.
- **Set an API key.** A container sees every request as coming from another machine (Docker's gateway), so without `FLLM_API_KEY` the page can show things but not change them. With the key (it is an admin key) the page works as on your own computer: enter the key in the page when it asks.
- **No browser inside.** The agent's browser needs a Chromium-family browser in the container; the images do not contain one (see [docker.md](../docker.md)).
- **Restarting.** In a container the server starts itself again in place (same process, so the container keeps running). That is what "Restart the server now"
  on Settings > Engine and loading another model do. If that ever fails the process ends and the restart policy of the container (`restart: unless-stopped`,
  Kubernetes' default) starts it again. `FLLM_CONTAINER=1` forces this behaviour where fLLM cannot tell it runs in a container.
