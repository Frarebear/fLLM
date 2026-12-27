# Desktop app

The desktop app is a native program written in Rust ([iced](https://iced.rs): no web view, no Chromium). It has the chat, the coding agent
(browser, computer use, sub-agents, skills, MCP), the model manager and the settings of the [Studio](studio.md), and it comes with the server.
Unpack it, start `fllm-app`, and pick a model on the first start. No terminal is needed.

## Download: one installer per system

Download **one file** for your system. It carries the app and the standard engine (CPU and Vulkan; on macOS the Metal build), so it works
offline at once and needs no administrator rights. On the first start the app looks at your graphics card and offers the engine that fits
it (see *The engine for your card* below); until you download it, the standard engine drives the card through Vulkan.

| System | Installer (one file) | What is in it |
|---|---|---|
| Windows x86_64 | `fLLM_<version>_x64-setup.exe` | app + standard engine, Start menu entry, desktop shortcut, uninstaller; installs for your user |
| Linux x86_64 | `fLLM_<version>_x86_64.AppImage` | app + standard engine in one file, no install; needs FUSE, or run it with `--appimage-extract-and-run` on a system without FUSE |
| Linux x86_64 (Debian family) | `fllm_<version>_amd64.deb` | the same files in `/opt/fllm`, with an icon and a menu entry |
| macOS (Apple silicon) | `fLLM_<version>_aarch64.dmg` | `fLLM.app` (drag it to Applications); unsigned, see below |

Every installer has a `.sha256` file and a cosign signature (`.sigstore.json`) beside it on the release page, like the engine archives.
The per-build archives stay as they are: a `-cuda` or `-rocm`/`-hip` archive for a graphics card, and the standard archive, are what the
app's own update downloads and what `install.sh`, `install.ps1`, winget, scoop, Homebrew, AUR and Nix name today. Those names are
unchanged; the per-variant Windows setups of earlier releases (`fLLM-cuda_<version>_x64-setup.exe`, `fLLM-hip_<version>_x64-setup.exe`)
are no longer built, and the one setup above updates them in place (same uninstall entry, same folder).

**Windows:** `/S` installs silently, `/D=<folder>` picks the folder; the uninstaller accepts `/S` too. The release workflow installs
and uninstalls the setup on a Windows runner before it publishes it. The app is not signed with a system certificate, so Windows may show
a warning on the first start.

**Linux AppImage without FUSE:** `chmod +x fLLM_<version>_x86_64.AppImage`, then `./fLLM_<version>_x86_64.AppImage` on a system with
FUSE. Without FUSE (many servers and containers), run `./fLLM_<version>_x86_64.AppImage --appimage-extract-and-run` instead: it unpacks
itself to a temporary folder and starts from there. The **deb** needs no FUSE: `sudo apt install ./fllm_<version>_amd64.deb` (it is the
one installer that asks for administrator rights, because it writes `/opt/fllm` and the menu entry; removing the package keeps your
chats and settings, which live in your user data folder).

**macOS, unsigned build:** the dmg is **not signed with a paid developer certificate and not notarized**, so Gatekeeper refuses the
first open ("fLLM.app cannot be opened because the developer cannot be verified"). That is expected for this build, and this is all
you have to do: drag `fLLM.app` to Applications, then **right-click (or Control-click) it and choose Open, then Open again** in the
dialog. Or, in a terminal: `xattr -cr /Applications/fLLM.app`, then open it. After that first open, macOS starts it like any other app.
The same words are in the `README.txt` inside the image. ([docs/user/desktop.md](desktop.md) is this page.)

How it works: when no server answers, the app starts `fllm-rs studio` (next to the app, or `FLLM_RS`, or on the PATH) on a free local port and
stops it when the window closes. A server that is already there (`FLLM_URL`, a Docker container, port 8080) is used as it is and left alone.
If the server cannot start, the screen says why, and `server.log` in the data folder has its output. Models are kept in the usual fLLM
model folder, shared with the command line; chats and settings of the app are in `~/.local/share/fllm-app` (Windows and macOS: the data folder of
the system; `FLLM_APP_DATA` moves it).

## The engine for your card (first start)

The installers carry the standard engine, which works everywhere. On the first start of the app (a fresh data folder, and no downloaded
engine of this release yet) a page looks at your graphics card and shows, with its size from the release and the reason:

* **NVIDIA:** the CUDA engine, when the card's compute capability is in the build (sm_75 and newer; Pascal and Volta cards such as the
  GTX 10 series and V100 are not in the CUDA build and run through Vulkan in the standard engine) and the driver fits CUDA 12.8 (from
  the 12.x family floor, 525.60.13 on Linux and 528.33 on Windows; from the toolkit driver on, 570.26/570.65, with no extra note).
  Between the floors the engine is offered with a note and tried once before anything is replaced. An older driver, a card below
  sm_75, or no driver/compute reading is not offered CUDA.
* **AMD:** the HIP engine, when the build carries kernels for your card's target (the targets of `rust/engine/hip/default_archs.txt`).
  A card outside that list gets the standard engine through Vulkan, and the page says so.
* **Intel and other cards:** no separate build exists; the standard engine drives them through Vulkan.
* **No card:** the standard engine on the CPU.

With two cards of different makers, the first one listed decides the recommendation; the other builds stay reachable behind
*More engines*, each marked when this PC cannot start it. Nothing is downloaded before you press the button. The download shows
progress, can be paused, and picks up where it stopped after a closed app (it keeps a part file). Before anything is replaced, the
checksum of the release is compared, the new engine is started once on a side port and must answer `/health`, and only then is it put
in place: if any step fails, the engine that was installed stays, byte for byte. *I already have the file* takes a bundle file you
downloaded on another PC (the desktop bundle of this release: a `.zip` on Windows, a `.tar.gz` on Linux and macOS) and checks it the
same way. Downloaded engines live in `engine/<build>` of the app data folder and are preferred over the engine beside the app from the
next start on; `FLLM_ENGINE_VARIANT=base|cuda|amd` forces the offer. With no network, the page says so and keeps the file choice open.

## Updates

*Settings, Desktop app, Updates* looks at the releases (at the start and on a button) and, when a newer one has the bundle of **your build** (a
standard app gets the standard bundle, a CUDA app the CUDA one, an AMD app the AMD one), downloads it, checks it against its `.sha256`, unpacks it
and offers *Restart to update*. A release without your build is not replaced by another one: the app says so and opens the release page.
*Update automatically* (on by default) only downloads; installing is always your button. The check finds damaged downloads; it does not prove who
made the file, because the cosign signature is not verified by the app yet.

## Features

* **One window:** starting the app again brings the open window to the front instead of starting a second one.
* **Tray icon and keeping running** (off by default), **start when I sign in** (off), a global **quick entry hotkey** (default Ctrl+Alt+Space) that
  opens a new chat with the cursor in the message field. Settings, Desktop app. Some Linux desktops (Wayland) do not allow global hotkeys, and on
  GNOME the tray needs an app-indicator extension.
* **Window place:** size and position are remembered. A maximized window comes back as a window of the screen's size.
* **Browser and computer use** of the coding agent: [studio.md](studio.md). The browser panel shows the page live and takes your clicks and keys;
  computer use asks before every action and stops with STOP, Esc three times or Ctrl+Alt+Shift+Esc.
* **Answers with pictures:** math in LaTeX, charts (```` ```chart ````), Mermaid diagrams and SVG are drawn in the answer (Settings, General,
  *Charts, diagrams and math in answers*).
* **Pasting:** an image on the clipboard is attached to the message, a very long text becomes a file.
* **Links to other sites** open in your default browser.
* **Light or dark:** follows the system until you choose a theme.

The behaviour of every part is compared with the web Studio's own scripts in `desktop/native/tests`; what is built, what was only tried without
a display and what is not done is listed in [desktop/native/PARITY.md](../../desktop/native/PARITY.md) and [desktop/native/README.md](../../desktop/native/README.md).

## Build it yourself

```sh
cargo build --release --locked        # in desktop/native; needs no system library besides the graphics driver
FLLM_RS=/path/to/fllm-rs ./target/release/fllm-app
./packaging/build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR   # AppImage + deb from an assembled bundle folder
./packaging/build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR          # dmg with fLLM.app (macOS only)
```

The release workflow (`release.yml`) builds the engine archives for a tag and then the bundles and installers (`native-bundle.yml`, also startable by hand with a tag).
