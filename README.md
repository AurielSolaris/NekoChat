<!-- Layout uses HTML attributes only (align/width/height): GitHub strips CSS from READMEs. -->
<p align="center">
  <img src="app/branding/icons/app-icon.svg" alt="NekoChat app icon" width="128" height="128">
</p>

<h1 align="center">NekoChat</h1>

<p align="center">
  <b>Private, on-device AI chat for Android.</b><br>
  GPT-2, Qwen3, Granite 4.0-H and Daughter models from <code>.safetensors</code> or <code>.pt</code>, on a custom C++ engine running on Vulkan, OpenGL ES or the CPU.
</p>

<p align="center">
  <sub>Kotlin · Jetpack Compose · Room · JNI · C++17 · Vulkan · OpenGL ES 3.1 · NEON · aria2</sub>
</p>

<p align="center">
  <a href="https://f-droid.org/packages/app.auriel.realm.nekochat/"><img src="https://f-droid.org/badge/get-it-on.png" alt="Get NekoChat on F-Droid" height="80" align="middle"></a>
  <a href="https://ko-fi.com/aurielsolaris"><img src="https://storage.ko-fi.com/cdn/kofi2.png?v=3" alt="Support NekoChat on Ko-fi" height="54" align="middle"></a>
</p>

<p align="center">
  <a href="https://github.com/AurielSolaris/NekoChat/releases/download/v0.2.2/app-release.apk">Download v0.2.2 APK</a> ·
  <a href="https://github.com/AurielSolaris/NekoChat/releases/tag/v0.2.2">GitHub prerelease notes</a>
</p>

<table align="center">
  <tr>
    <td align="center"><img src="docs/screenshots/2-chats.png" alt="Chats list" width="200"><br><sub><b>Chats</b>: home screen</sub></td>
    <td align="center"><img src="docs/screenshots/3-chat.png" alt="Chat with Qwen3" width="200"><br><sub><b>Chat</b>: Qwen3-0.6B, streaming</sub></td>
    <td align="center"><img src="docs/screenshots/4-settings.png" alt="App settings" width="200"><br><sub><b>Settings</b>: name, folder, model</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/5-chat-settings.png" alt="Per-chat settings" width="200"><br><sub><b>Chat settings</b>: per chat</sub></td>
    <td align="center"><img src="docs/screenshots/6-download-models.png" alt="Download models" width="200"><br><sub><b>Download models</b>: Hugging Face</sub></td>
    <td align="center"><img src="docs/screenshots/7-about.png" alt="About page" width="200"><br><sub><b>About</b>: version, licenses</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/8-confirm-clear.png" alt="Confirmation before clearing a chat" width="200"><br><sub><b>Destructive actions</b> ask first</sub></td>
    <td align="center"><img src="docs/screenshots/9-downloader-settings.png" alt="Downloader choice in Settings" width="200"><br><sub><b>Downloader</b>: aria2 or Fetch</sub></td>
    <td align="center"><img src="docs/screenshots/10-memory.png" alt="Memory in use in Settings" width="200"><br><sub><b>Memory</b>: what the model uses</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/11-precision-theme.png" alt="Weight precision chips" width="200"><br><sub><b>Weight precision</b>: FP16 / FP8 / FP4</sub></td>
    <td align="center"><img src="docs/screenshots/12-themes.png" alt="Theme page with Rose, Ocean and Gothic Pink" width="200"><br><sub><b>Themes</b>: Rose, Ocean, Gothic Pink</sub></td>
    <td align="center"><img src="docs/screenshots/13-accessibility.png" alt="Accessibility page with read aloud and Kokoro voices" width="200"><br><sub><b>Accessibility</b>: read aloud, Kokoro</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/15-gothic-pink.png" alt="Chats screen in Gothic Pink with a good-afternoon greeting" width="200"><br><sub><b>Gothic Pink</b>: greeting by time of day</sub></td>
    <td align="center"><img src="docs/screenshots/16-gothic-chat.png" alt="Chat with Granite 4.0-H 350M in Gothic Pink" width="200"><br><sub><b>Granite 4.0-H</b>: 350M on the CPU</sub></td>
    <td align="center"><img src="docs/screenshots/17-gothic-settings.png" alt="Settings in Gothic Pink with Granite's memory use" width="200"><br><sub><b>Settings</b>: Granite, FP8, 370 MB</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/18-add-models.png" alt="Download models with Granite 4.0-H suggestions" width="200"><br><sub><b>Download models</b>: Granite 350M / 1B</sub></td>
    <td align="center"><img src="docs/screenshots/19-gothic-accessibility.png" alt="Accessibility page in Gothic Pink" width="200"><br><sub><b>Accessibility</b>: in Gothic Pink</sub></td>
    <td align="center"><img src="docs/screenshots/20-gothic-about.png" alt="About page in Gothic Pink, version 0.2.0" width="200"><br><sub><b>About</b>: 0.2.0, licenses</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/21-voice-input.png" alt="Chat input bar recording voice input" width="200"><br><sub><b>Voice input</b>: tap the mic, talk</sub></td>
    <td align="center"><img src="docs/screenshots/22-voice-input-settings.png" alt="Voice input settings with the Granite Speech models" width="200"><br><sub><b>Voice input settings</b>: Granite Speech</sub></td>
  </tr>
  <tr>
    <td align="center" width="200"><sub>Screenshots: Samsung Galaxy M31 (Exynos 9611, Mali-G72), release build, Qwen3-0.6B or
      Granite 4.0-H 350M loaded from a folder picked with the system picker.</sub></td>
  </tr>
</table>

NekoChat runs local language models with its own C++ inference engine and ships with no ML
framework dependencies. It uses Vulkan, OpenGL ES or the CPU, whichever the device supports.

- **App ID:** `app.auriel.realm.nekochat`
- **Android:** minSdk 21 (Android 5.0, the lowest Jetpack Compose supports), target/compile SDK 36 (Android 16)
- **ABI:** arm64-v8a
- **Supported architectures:** GPT-2 (`model_type: gpt2`, all sizes and fine-tunes) and Qwen3 dense
  models (`model_type: qwen3`, e.g. Qwen3-0.6B / 1.7B / 4B) and IBM Granite 4.0-H dense hybrids
  (`model_type: granitemoehybrid` without experts: granite-4.0-h-350m, granite-4.0-h-1b; CPU only),
  plus [Daughter (EIM1)](https://huggingface.co/Sauers/daughter-eim1) for Chinese poetry completion (FP32 on CPU)
- **License:** [GPL-3.0-or-later](LICENSE)
- **Branding & UI rules:** [`app/branding/BRANDING+UI.md`](app/branding/BRANDING+UI.md)

## Features

- **First run asks for just a name and a model.** After that NekoChat opens on the chats list;
  name, models folder, model and compute backend are changed in **Settings** (gear icon), which
  also links to the **About** page.
- **Models folder chosen with the system folder picker.** NekoChat keeps read access to that one
  folder and rescans it every 3 s, so new model subfolders appear on their own.
- **Model downloads from Hugging Face** (*Settings → Download models*): one-tap Qwen3-0.6B,
  Granite 4.0-H 350M / 1B, GPT-2 and Daughter, or enter an `owner/model` repo.
  NekoChat checks the repo's `config.json` for compatibility before downloading the weights. Choose the downloader in Settings:
  **aria2 (multi-thread)**, **aria2 (single-thread)** or **Fetch (single-thread)**. All of them
  resume where they stopped and show a progress notification.
- **Multiple chats**, stored in a Room database together with every preference.
- **Per-chat settings page:** temperature, top-k, top-p, repetition penalty and window, max reply
  length (up to 4096 tokens), seed, persona, chat name.
- **Destructive actions confirm first:** deleting a chat, clearing its messages and cancelling a
  download each show a dialog whose red confirm button names the action.
- **GPU switching.** *Auto* tries Vulkan, then OpenGL ES 3.1, then CPU (NEON). A backend is used
  only after it passes a numerical self-test against the CPU kernels, and failures fall through
  to the next one.
- **Weight precision: FP16, FP8 or FP4** (*Settings → Weight precision*). Weights are quantized
  while the model loads, in blocks of 32 with one f16 scale each; FP8 checkpoints load directly.
  FP8 halves the memory with nearly identical answers; FP4 quarters it and is the fastest on the CPU.
  Daughter uses FP32.
- **Memory indicator:** Settings shows what the model occupies (weights, chat memory, buffers,
  whole app); the chat header shows backend, precision, speed and memory.
- **Themes:** NekoChat **Rose** (default), NekoChat **Ocean** (Solarized Dark with pastel blues) and
  NekoChat **Gothic Pink** (near-black plum with soft pink; WCAG 2.2 AA on every surface: text
  >= 4.6:1, control outlines >= 3.1:1).
- **Fonts:** Open Sans for text, Spectral for headings. The Chats screen greets you by time of day.
- **Read aloud and narration** (*Settings → Accessibility*): replies read aloud, screens and actions
  narrated. Voices come from **Kokoro-82M** running on the phone's CPU (downloaded on request,
  about 340 MB, 28 English voices, FP16/FP8/FP4) or from the phone's own text-to-speech; de-Googled
  phones without a TTS engine use Kokoro.
- **Voice input:** tap the mic in a chat, talk, tap again: **Granite Speech 5.0 TurboCTC** (IBM,
  470M, English) turns it into text on the phone's CPU and the recording never leaves it. Two
  models: Granite Speech NC (default, most accurate, CC BY-NC-SA 4.0: personal, non-commercial use)
  and Granite Speech (Apache 2.0). Downloaded on request (950 MB) from *Settings → Accessibility*
  or when the mic is first tapped; FP16/FP8/FP4. The model loads on the first tap and leaves memory
  two minutes after the last dictation.
- **Redo and edit:** redo the last reply, or edit one of your messages and resend (later messages
  are replaced). Both reuse the KV cache up to the first changed token.
- **ReALM v0.1.0** checkpoints (a `realm.json` marker next to a GPT-2 checkpoint) get ReALM's own
  chat format, 512-token window and sampling defaults; see *Chat formats*.
- **KV-cache prefix reuse** across turns: only new tokens are processed.
- **Glass UI** with the maneki-neko mascot, built to stay cheap (see *Rendering*).

## Adding a model

### Download (easiest)

*Settings → Download models*. Files go to NekoChat's own folder
(`/sdcard/Android/data/app.auriel.realm.nekochat/files/models/`) and the model shows up in the
model list when the download completes. Partial downloads live in `models/.downloads/` until every
file is complete, so a half-downloaded model can never be selected.

### Try Daughter (EIM1)

1. In **Settings → Download models**, select **Daughter (EIM1)** (2.6 MB).
2. Select Daughter as your model and send the start of a poem, such as `今夜的月`.

Daughter continues the text of your latest message using a rolling 128-character window.
It runs on the CPU with FP32 weights. To import it from a folder, use the checkpoint's
`config.json` and `model.safetensors`. [Hugging Face model card](https://huggingface.co/Sauers/daughter-eim1)

### From a folder

1. Put each model in its own folder:

   | File | Required |
   |------|----------|
   | `config.json` | yes (see supported architectures above) |
   | `model.safetensors` (sharded `*.safetensors` also work) **or** `model.pt` / `pytorch_model.bin` / `*.pth` | yes |
   | `vocab.json` + `merges.txt`, **or** `tokenizer.json` | yes, except for Daughter, whose vocabulary is in `config.json` |

2. Put those folders inside one parent folder, e.g. `Internal storage/NekoModels/qwen3-0.6b/`.
3. In NekoChat tap **Choose folder** (setup or Settings), then pick the parent folder (`NekoModels`).

Folders that can't be used are listed with the reason, e.g. a missing tokenizer or an
unsupported architecture. The app-private models folder is scanned too (handy for `adb push`).

`.pt` support covers the zip-based `torch.save` format (PyTorch ≥ 1.6), read by a small built-in
pickle reader: plain `state_dict`s and checkpoints wrapping one. Weights may be F32, F16 or BF16
(Qwen3 ships BF16; it is converted to f16 exactly while loading).

### How picked-folder models reach the engine

The native engine memory-maps weight files by path, but the folder picker only grants content
URIs. `ModelRepository.open()` opens each needed file with `ContentResolver.openFileDescriptor`
and builds a temporary directory of symlinks, named after the files, that point to
`/proc/self/fd/N`. The engine's `openReadOnly()` follows those links and `dup`s the already-open
descriptor instead of reopening the path, which scoped storage would deny. Weights are copied into
engine-owned buffers while loading, so the descriptors are closed as soon as the model is ready.

## Chat formats

| Architecture | Prompt | Reply ends at |
|--------------|--------|---------------|
| GPT-2 (base model) | Transcript: persona line, then `Name: …` / `Neko: …` turns | first newline or speaker label |
| ReALM v0.1.0 (GPT-2 + `realm.json`, `realm-v1`) | ReALM's training format: `\nuser: …\nassistant:` per turn, no preamble, no BOS/EOS; newest 512 tokens kept | `\nuser:` or a blank line (replies may span lines) |
| Qwen3 | ChatML (`<\|im_start\|>system/user/assistant`) with thinking disabled: the reply starts after an empty `<think></think>` block, as `apply_chat_template(enable_thinking=False)` renders it | `<\|im_end\|>` token |
| Granite 4.0-H | Granite 4.0's template (`<\|start_of_role\|>role<\|end_of_role\|>text<\|end_of_text\|>`) with Neko's persona as the system message, no tools or documents | `<\|end_of_text\|>` token |
| Daughter (EIM1) | Latest message as a poem prefix. NekoChat adds the opening `~` when needed. | Reply length limit or manual stop |

Typed text can't inject control tokens: `<|` in user text is split before tokenizing.

## Model downloads

The UI depends only on `ModelDownloadService` (start / pause / resume / cancel / dismiss, the
downloader and DNS choice, plus a `StateFlow` of downloads). The implementation,
`HubDownloadService`, resolves a repo's files with the Hugging Face API, stages them in
`models/.downloads/`, keeps the download list in Room, runs a `dataSync` foreground service with a
progress notification, and moves the folder into `models/` when every file is complete. The bytes
are moved by a `TransferEngine`:

| Downloader (*Settings → Downloads*) | Engine | Connections per file | Resumes from |
|---|---|---|---|
| aria2 (multi-thread), default | `Aria2Engine` | 8 | `.aria2` control files |
| aria2 (single-thread) | `Aria2Engine` | 1 | `.aria2` control files |
| Fetch (single-thread) | `FetchEngine` (Android `HttpURLConnection`) | 1 | HTTP `Range` from the file length |

Partial files are engine-specific, so every download remembers the engine it started with and is
always resumed by it; the setting applies to new downloads.

`Aria2Engine` runs aria2 1.37.0, shipped as `jniLibs/arm64-v8a/libaria2c.so`
(only the native library directory is executable on Android 10+; `useLegacyPackaging` extracts
it) and runs it as a child process with JSON-RPC on `127.0.0.1`, a random port and a random
secret, and a CA bundle assembled from Android's trusted roots, so HTTPS certificates are
verified. Android kills it together with the app's process group. Its resolver is selectable:
**System DNS** (default; Private DNS and VPN DNS apply) or **Built-in DNS** (aria2's c-ares
resolver with Cloudflare, Google and Quad9). Fetch and the Hugging Face API lookups always use the
system resolver.

Before downloading, the service checks whether Android is blocking NekoChat's network access
(some ROMs switch it off for newly installed apps) and, if so, says so and offers a button to the
app's network settings.

Adding another downloader means writing one `TransferEngine`; the screens don't change.

## Project layout

```
app/
├── branding/                    canonical SVG mascot, app icon, wordmark, palette + BRANDING+UI.md
├── ui/                          Jetpack Compose UI (com.nekochat.ui)
│   ├── MainActivity.kt          navigation: Setup (first run) · Chats → Chat → Chat settings · Settings → About / Download models
│   ├── ChatViewModel.kt         app state, preferences, model loading, generation orchestration
│   ├── ChatStore.kt             one-time import of data saved by pre-Room builds
│   ├── Components.kt            shared components (top bar, buttons, chips, confirm dialog, mascot)
│   ├── ModelPicker.kt           models folder + model list + backend chips (Setup and Settings)
│   ├── SetupScreen.kt / ChatsScreen.kt / ChatScreen.kt / ChatSettingsScreen.kt
│   ├── SettingsScreen.kt / AboutScreen.kt / AddModelsScreen.kt
│   └── theme/Glass.kt           design tokens, glass surfaces, backdrop
├── architecture/
│   ├── CMakeLists.txt           native build + shader embedding
│   ├── shared/
│   │   ├── cpp/                 engine core
│   │   │   ├── model.*          Model interface, backend selection, architecture factory
│   │   │   ├── tensor_store.*   safetensors + torch zip/pickle loaders (mmap, zero copy)
│   │   │   ├── tokenizer.*      byte-level BPE and Daughter's Unicode character vocabulary
│   │   │   ├── cpu_ops.*        NEON kernels (f16 weights, f32 activations, f16 KV cache)
│   │   │   ├── thread_pool.*    worker pool pinned to the performance cores
│   │   │   ├── sampler.*        temperature / top-k / top-p / repetition penalty
│   │   │   ├── engine.*         generation loop, KV prefix reuse, stop tokens, UTF-8 streaming
│   │   │   ├── jni_bridge.cpp   JNI surface
│   │   │   ├── gpu/             compute.h, vk_compute.cpp, gl_compute.cpp, shaders/*.comp
│   │   │   └── tools/cli_main.cpp  on-device validation / benchmark / bisect tool
│   │   └── kotlin/
│   │       ├── engine/          NativeBridge, InferenceEngine, ModelRepository, ChatFormat
│   │       ├── data/            Room database: preferences, chats, messages, downloads
│   │       └── download/        ModelDownloadService, HubDownloadService, TransferEngine
│   │                            (Aria2Engine, FetchEngine), HuggingFaceHub, DownloadForegroundService
│   ├── gpt2/
│   │   ├── cpp/gpt2_model.*     GPT-2 forward pass (CPU + GPU graphs)
│   │   └── kotlin/              Gpt2ChatFormat (transcript prompt, stop sequences)
│   ├── qwen3/
│   │   ├── cpp/qwen3_model.*    Qwen3 forward pass (RMSNorm, GQA + q/k norm, RoPE, SwiGLU)
│   │   └── kotlin/              Qwen3ChatFormat (ChatML, no-think)
│   ├── granite/
│   │   ├── cpp/granite_model.*  Granite 4.0-H forward pass (Mamba2 + NoPE GQA hybrid, SwiGLU, muP
│   │   │                        multipliers; recurrent state with restore points)
│   │   └── kotlin/              GraniteChatFormat (role tags)
│   └── daughter/
│       ├── cpp/daughter_model.* Daughter forward pass (FP32, causal attention and character copying)
│       └── kotlin/              DaughterChatFormat (poem prefix)
├── architecture/granite_speech/
│   └── cpp/granite_speech_model.*  Granite Speech 5 CTC: log-mel + delta front end, conformer
│                                   (block attention with Shaw positions, stride-2 subsampling,
│                                   self-conditioning), greedy CTC; both tokenizers
├── schemas/                     Room schema history (commit it)
└── src/main/                    manifest, resources, jniLibs (aria2c), assets/licenses
```

## Threading

| Thread | Work |
|--------|------|
| **main** (UI) | Compose state and layout. Never runs model code. |
| **RenderThread** (HWUI) | GPU rendering of the UI. |
| **neko-inference** | Every JNI call: load, tokenize, generate. Owns the Vulkan device / EGL context. Nice 4. |
| **native workers** | CPU matmul/attention workers, pinned to the performance cores (big/prime cluster, found via `cpu_capacity`). Nice 4; at least two cores always stay free. |
| **IO (serial)** | Room writes, in order; the download service's state machine. |
| **aria2c** (child process) | Network transfers, driven over local JSON-RPC. |

Tokens reach the UI through a lock-free `StreamBuffer`. The chat screen samples it once per frame
(`withFrameNanos`), so a fast model can never cause more than one recomposition per vsync.
Memory stats are read with an atomic, lock-free native call, never through the busy inference thread.

The inference threads run at nice 4: below the UI, the RenderThread and the keyboard, so typing
stays smooth on the CPU backend while a model generates (measured: frame times stay at the idle
baseline on a Galaxy M31). Nice 10 and above would move them to the little cores.

## GPU backends

Both GPU backends run the **same GLSL kernels** (`architecture/shared/cpp/gpu/shaders`):
embedding gather, LayerNorm/RMSNorm, f16 matmul, KV store, attention, Qwen3 q/k-norm + RoPE, SwiGLU.

- **Vulkan:** kernels are compiled to SPIR-V at build time with the NDK's `glslc`. `libvulkan.so`
  is loaded at runtime with `dlopen`, so devices without Vulkan still start.
- **OpenGL ES 3.1:** the same sources are compiled by the driver at runtime, in a headless EGL
  context. Dispatches are separated with `glMemoryBarrier(GL_ALL_BARRIER_BITS)`, because Mali
  drivers don't reliably honour the narrower storage barrier between back-to-back dispatches.

A forward pass is submitted one layer at a time with at most one layer in flight, and completion is
polled rather than waited for inside the driver, so the UI's frames can reach the GPU between
layers. Vulkan asks for a low-priority queue, EGL for a low-priority context where available. Only
the logits are read back. Weights are f16 or FP8/FP4 blocks (`matmul_q8` / `matmul_q4`) and the
KV cache is f16. Attention walks the cache in tiles
of 1024 keys with an online softmax, so shared memory doesn't limit the context. Large embedding
tables (Qwen3: 152K × 1024) are split across buffers to stay within storage-buffer and dispatch
limits.

| Model | Context (CPU) | Context (GPU) |
|-------|---------------|---------------|
| GPT-2 | 1024 (trained length) | 1024 |
| Qwen3 | 8192 (KV cache committed as it fills) | 4096 |
| Granite 4.0-H | 16384 (only the attention layers keep a KV cache) | - (CPU only) |

Granite's Mamba layers carry a recurrent state instead of a per-position cache, so it can't be
rewound to an arbitrary token. The engine ends a prefill batch one token before the end of each
prompt and the model saves its state there (two restore points, f32: 23 MB each for 350M, 58 MB
for 1B). Redo resumes from the newest point; editing the last message resumes from the one before.
Continuing a chat needs no restore at all.

The GPU self-test runs every kernel (including a chained layernorm → matmul submission and
attention past 1024 keys) against the CPU before a backend is trusted, so driver bugs fall back to
the next backend instead of producing garbage.

## Rendering

Real glassmorphism blurs whatever sits behind each panel, every frame. NekoChat gets the look
without that cost:

- The backdrop is a static One Dark gradient with two faint glows. `drawWithCache` builds it once
  per resize.
- Panels are translucent Surface fills with a faint pink tint and a hairline highlight. No
  `RenderEffect`, no blur passes, no offscreen layers.
- The chat list is a keyed `LazyColumn` with `reverseLayout`. Only the streaming bubble
  recomposes while tokens arrive. The only looping animation is the typing indicator.

## Building

Requirements: Android SDK 36, NDK 28.2.13676358, CMake 3.22.1, JDK 17+.

```sh
bash gradlew assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

### aria2 from source

`libaria2c.so` is the APK's only prebuilt binary, and it can be rebuilt from pinned, checksummed
sources (aria2, OpenSSL 3.5 LTS, zlib, expat, c-ares, libssh2) for the app's minSdk:

```sh
tools/build-aria2.sh        # needs a Linux host (WSL is fine); downloads its own NDK into ~/nekochat-aria2
```

It replaces `app/src/main/jniLibs/arm64-v8a/libaria2c.so` and refreshes the libraries' license
texts in `app/src/main/assets/licenses/`. NekoChat builds and runs without the binary: Settings
then offers only the Fetch downloader.

### F-Droid

[Download NekoChat from F-Droid](https://f-droid.org/packages/app.auriel.realm.nekochat/).

The store listing (title, descriptions, icon, screenshots, per-version changelogs) lives in
`fastlane/metadata/android/en-US/`. The APK carries no Google dependency-metadata block, and a
recipe can delete the committed `libaria2c.so` and rebuild it with `tools/build-aria2.sh`.

### Signing release builds

1. Generate a keystore once (`keytool` ships with the JDK). Keep the file and passwords safe:
   every future update must be signed with the same key.

   ```sh
   keytool -genkeypair -v -keystore nekochat-release.jks -alias nekochat \
     -keyalg RSA -keysize 4096 -validity 10000
   ```

   On Windows, if `keytool` isn't on the PATH, call it from the JDK:

   ```powershell
   & "$env:JAVA_HOME\bin\keytool.exe" -genkeypair -v -keystore nekochat-release.jks -alias nekochat -keyalg RSA -keysize 4096 -validity 10000
   ```

2. Create `keystore.properties` in the project root. It's git-ignored, as are `*.jks` files.

   ```properties
   storeFile=nekochat-release.jks
   storePassword=your-store-password
   keyAlias=nekochat
   keyPassword=your-key-password
   ```

3. Run `bash gradlew assembleRelease` to build `app/build/outputs/apk/release/app-release.apk`.
   Without `keystore.properties`, release builds fall back to the debug key.

To check a signature: `apksigner verify --print-certs app-release.apk` (from `build-tools`).

### Validating the engine on a device

The CLI checks the tokenizer and greedy decoding against Hugging Face `transformers` output,
reports speed, and can bisect a GPU backend against the CPU layer by layer and op by op (for any
supported architecture):

```sh
cmake -S app/architecture -B build-cli -G Ninja -DNEKO_BUILD_CLI=ON \
  -DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-21 -DCMAKE_BUILD_TYPE=Release
ninja -C build-cli nekochat_cli
adb push build-cli/nekochat_cli <model-dir> /data/local/tmp/neko/
adb shell /data/local/tmp/neko/nekochat_cli /data/local/tmp/neko/qwen3 --backend vulkan --ref reference.json
adb shell /data/local/tmp/neko/nekochat_cli /data/local/tmp/neko/qwen3 --backend gl --bisect
```

`reference.json` holds tokenizer ids and greedy continuations produced with `transformers`
(float32).

Quantization tools: `--weights fp16|fp8|fp4` picks the precision; `--kl text.txt -n 160` reports
perplexity, KL divergence and top-1 agreement against an FP16 CPU reference; `--check-quant`
compares the CPU FP8/FP4 kernels with a dequantized reference; `--bench` times decode-shaped matmuls.

## Measured performance

Samsung Galaxy M31 (Exynos 9611: 4× A73 + 4× A53, Mali-G72 MP3), f16 weights, greedy decode:

| Model | Backend | Decode | Matches HF reference |
|-------|---------|--------|----------------------|
| GPT-2 small (124M) | CPU (NEON, 4 big cores) | ~31 tok/s | ✅ exact |
| GPT-2 small (124M) | Vulkan | ~20.3 tok/s | ✅ exact |
| GPT-2 small (124M) | OpenGL ES 3.1 | ~19.8 tok/s | ✅ exact |
| Qwen3-0.6B | CPU (NEON, 4 big cores) | ~6.1 tok/s | ✅ exact |
| Qwen3-0.6B | Vulkan | ~5.0 tok/s | ✅ exact |
| Qwen3-0.6B | OpenGL ES 3.1 | ~4.7 tok/s | ✅ exact |
| Granite 4.0-H 350M | CPU (NEON, 4 big cores) | ~11 tok/s | ✅ exact |
| Granite 4.0-H 1B | CPU (NEON, 4 big cores) | ~2.7 tok/s | ✅ exact |

Voice input, Granite Speech 5.0 TurboCTC NC against transformers (fp32) on LibriSpeech clips:
identical log-mel features (max difference 1.6e-5), hidden states within 7e-5 of the reference's
range after every checked block, identical per-frame CTC ids and transcripts (FP16 and FP8; FP4
flips about 1% of frames, same text). The encoder runs at about 0.7x real time on 4x A73 (12.5 s of
speech in 8.7 s). Both tokenizers (SentencePiece pieces for -nc, byte-level BPE for Apache) decode
exactly as the `tokenizers` library does.

Prompts and speech frames (16 rows or more) use a GEMM kernel: weight panels are dequantized to f32
once per call and K is walked in cache-sized slices, 25-29 GFLOP/s on the A73 cores (the per-row
kernels manage 8-24). Chat prefill gets faster too; every chat model still matches its reference.

"Exact" means identical tokenizer ids and identical greedy continuations, including Qwen3's chat
template ("What is the capital of France?" → "The capital of France is **Paris**."). Decode is
memory-bandwidth bound; on this SoC the big CPU cores beat the small Mali GPU.

For Granite the tokenizer reference is `tokenizer.json` (the `tokenizers` library): transformers 5
rebuilds Granite's tokenizer from vocab.json/merges.txt with GPT-2's pre-tokenizer, which splits
digits and newlines differently from the cl100k pattern Granite ships.

Weight precision, Granite 4.0-H 350M (CPU; 160 tokens vs FP16): FP16 650 MB, perplexity 16.56;
FP8 346 MB, 16.98, KL 0.024, top-1 89%; FP4 184 MB, 23.98, KL 0.43, top-1 68%.

Weight precision, Qwen3-0.6B on the same phone (CPU; quality over 160 tokens vs FP16):

| Precision | Weights | CPU decode | Perplexity | KL vs FP16 | Top-1 agreement |
|-----------|---------|-----------|------------|------------|-----------------|
| FP16 | 1137 MB | 6.7 tok/s | 16.37 | 0 | 100% |
| FP8 | 604 MB | 6.9 tok/s | 16.47 | 0.011 | 93% |
| FP4 | 320 MB | 11.5 tok/s | 20.75 | 0.25 | 76% |

The A73 cores lack FP16 arithmetic and dot-product instructions, so FP8 is compute-bound here
(same speed, half the memory); cores with ARMv8.2 dotprod run FP4 through SDOT. On the Mali-G72
the quantized GPU kernels are ALU-bound too (Vulkan/GL 4.0–4.8 tok/s for every precision).

## Known limitations

- Qwen3 thinking mode is always off (replies start after an empty `<think></think>`).
- Voice input is English only and runs on the CPU (no GPU kernels for the conformer yet).
- Granite 4.0-H runs on the CPU only (no GPU kernels for the Mamba layers yet); Granite MoE models
  (4.0-H Tiny/Small) and the non-hybrid Granite 4.0 models aren't supported.
- The Qwen tokenizer's NFC normalization isn't applied (typed text is almost always NFC already).
- Downloads need network access for NekoChat. Some ROMs switch it off for new apps; NekoChat
  detects this and links to *App info → Mobile data & Wi-Fi → Allow network access*.
- On Mali GPUs the UI still stutters while a GPU backend generates (the compute work delays the
  UI's frames even one layer at a time). The CPU backend keeps the UI smooth.
- Quantization happens on every load (a few seconds); quantized weights aren't cached yet.

## Roadmap

- Cache quantized weights on disk for instant loads
- Optional thinking mode for Qwen3
- Auto mode that benchmarks backends and picks the fastest
- More architectures behind the same `Model` interface

## Support NekoChat

If you enjoy NekoChat, you can [buy me a coffee on Ko-fi](https://ko-fi.com/aurielsolaris). Every contribution helps me spend more time building and maintaining the app.

## Code contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AurielSolaris"><img src="https://github.com/AurielSolaris.png?size=72" width="72px" height="72px" alt="AurielSolaris"/><br /><sub><b>AurielSolaris</b></sub></a><br /><a href="https://github.com/AurielSolaris/NekoChat/commits?author=AurielSolaris" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/LinuxKernel44"><img src="https://github.com/LinuxKernel44.png?size=72" width="72px" height="72px" alt="LinuxKernel44"/><br /><sub><b>LinuxKernel44</b></sub></a><br /><a href="https://github.com/AurielSolaris/NekoChat/commits?author=LinuxKernel44" title="Code">💻</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

## Contributors

- [@LinuxKernel44](https://github.com/LinuxKernel44) — Tested [text selection and copying](https://github.com/AurielSolaris/NekoChat/pull/2) on Android.
- [@slavanap](https://github.com/slavanap) — Suggested [copying chat messages](https://github.com/AurielSolaris/NekoChat/issues/1).
- [@AravG-pixel](https://github.com/AravG-pixel) — Raised [the question of how to delete old models](https://github.com/AurielSolaris/NekoChat/issues/4).

## License

Copyright (C) 2026 AurielSolaris

This program is free software: you can redistribute it and/or modify it under the terms of the
GNU General Public License as published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without
even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If
not, see <https://www.gnu.org/licenses/>. The full text is in [LICENSE](LICENSE).

Every source file carries `SPDX-License-Identifier: GPL-3.0-or-later`.

Voice input uses IBM's [Granite Speech 5.0 TurboCTC](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc)
(Apache-2.0) or its [non-commercial sibling](https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc-nc)
(CC BY-NC-SA 4.0, personal and non-commercial use only), downloaded on request, not bundled; the
app shows each model's license before downloading.

Read-aloud uses [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) by hexgrad (Apache-2.0,
downloaded on request, not bundled) and bundles the English lexicons of
[misaki](https://github.com/hexgrad/misaki) (Apache-2.0).

The UI fonts are [Open Sans](https://github.com/googlefonts/opensans) (body) and
[Spectral](https://github.com/productiontype/Spectral) by Production Type (headings), both under the
SIL Open Font License 1.1 and bundled in `app/src/main/res/font/`.

The APK bundles [aria2](https://aria2.github.io/) 1.37.0 (GPL-2.0-or-later, statically linked
with OpenSSL, zlib, expat, c-ares and libssh2; `tools/build-aria2.sh` rebuilds it from source). It
runs as a separate program; the license texts of aria2 and each of those libraries ship in
`app/src/main/assets/licenses/` and are shown on the About page.

## Changelog

Full history: [`changelog.txt`](changelog.txt).

### 0.2.2 (2026-12-26)

- Added Daughter (EIM1), a 2.6 MB Chinese poetry model. Download it from **Settings → Download models**, then send a Chinese prefix such as `今夜的月` to continue the poem.

### 0.2.1 (2026-12-15)

- Long-press a message to select part of its text, or tap the copy button below it to copy the entire message. Both options work for your messages and assistant replies.
- Clarified the GPL-3.0-or-later license on the About screen.

### 0.2.0 (2026-10-08)

- New: **IBM Granite 4.0-H** (350M, 1B) on the CPU, matching transformers exactly; one-tap downloads.
- New: **voice input** with on-device **Granite Speech 5.0** (CTC, English): tap the mic, talk.
- New: **Gothic Pink** theme (WCAG 2.2 AA), Open Sans + Spectral fonts, time-of-day greeting.
- Faster prompts and speech: a GEMM kernel for 16+ rows (2-3x the old prefill throughput).

- New: **ReALM v0.1.0** support: checkpoints with a `realm.json` marker get ReALM's `user:` /
  `assistant:` format, a 512-token window and ReALM's sampling defaults.
- New: **redo** the last reply and **edit** your messages; both reuse the KV cache up to the
  first changed token.
- New: **read aloud and narration** with on-device **Kokoro-82M** (FP16/FP8/FP4) or the phone's
  text-to-speech, on a new Accessibility page; voice download offered during setup.

### 0.1.2 (2026-09-15)

- New: **weight precision** FP16 / FP8 / FP4 (quantized at load time; FP8 checkpoints supported),
  with CPU and GPU kernels. Qwen3-0.6B: FP8 halves memory at near-FP16 quality; FP4 is 1.7× faster on CPU.
- New: **memory indicator** in Settings and the chat header.
- New: **themes page** with NekoChat Rose (default) and NekoChat Ocean.
- Improved: UI / model separation: inference at nice 4, correct big-core detection, two cores
  always free, layer-by-layer GPU submission. CPU generation no longer slows the UI or keyboard.

### 0.1.1 (2026-09-15)

- Fixed: model downloads stopped right after the small files. aria2 was started with
  `--stop-with-process`, which can't see the app's process from inside the sandbox, so it shut
  itself down. Verified on device: GPT-2 downloaded with a SHA-256 match against Hugging Face.
- New: choose the downloader: aria2 (multi-thread), aria2 (single-thread) or Fetch (single-thread).
- New: detects when Android blocks NekoChat's network access and links to the setting that fixes it.
- Download status checks tolerate a busy downloader; errors are one readable sentence (details go to logcat).
- `ACCESS_NETWORK_STATE` permission; download table migrated to Room schema v2.

### 0.1.0 (2026-09-15)

- Custom C++ engine running **GPT-2** and **Qwen3** from `.safetensors` and `.pt`, matching Hugging
  Face `transformers` greedy output exactly on CPU, Vulkan and OpenGL ES.
- Hugging Face downloads through a `ModelDownloadService` interface (aria2 implementation),
  restricted to GPT-2 and Qwen3.
- Room database for preferences, chats and downloads; setup only on first run, then Settings and About.
- Confirmation dialogs and red styling for destructive actions; max reply length up to 4096 tokens.
- Backends: Vulkan, OpenGL ES 3.1 and CPU NEON, with automatic self-tested fallback.
- Release signing via `keystore.properties`; app ID `app.auriel.realm.nekochat`; licensed GPL-3.0.
