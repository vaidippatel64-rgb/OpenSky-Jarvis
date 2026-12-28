# OpenSky-Jarvis — Windows Voice, Vision & Automation AI

[![CI](https://github.com/vaidippatel64-rgb/OpenSky-Jarvis/actions/workflows/ci.yml/badge.svg)](https://github.com/vaidippatel64-rgb/OpenSky-Jarvis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Platform: Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6.svg)](#windows-quick-start)

A modular, local-first floating desktop AI assistant for Windows combining real-time **Gemini 4 Live** audio + screen vision with a **100% offline Ollama + Kokoro + Whisper fallback**, **63 modular tool plugins**, a **PySide6 Stark Command-Center HUD**, an optional **Brave/Chrome MV3 DOM extension**, an **MCP Hub**, and a lightweight native **`Jarvis.exe`** launcher.

---

## Architecture

```text
Voice / Hotkey (Ctrl+Alt+Space) / HUD Text Bar
        │
        ├── Primary: Gemini 4 Live (real-time audio + screen vision + barge-in)
        │             └─ Multi-key rotation + automatic quota failover
        └── Offline: openWakeWord → Whisper/Google STT → Router → Ollama → Kokoro TTS
                                                                  │
                                          ┌───────────────────────┴───────────────────────┐
                                          ▼                                               ▼
                              63 Modular Tool Plugins                        VisionActionAgent (do_screen_task)
                         (Apps, Spotify, WhatsApp, Files,               (Gemini 3.5 Flash Lite → 2.5/2.0 fallback
                        Memory, Study, Reminders, MCP Hub)              → OpenRouter → Local Ollama / VLM)
                                          │
                       Browser Priority: Extension → CDP → Playwright → WinRT OCR
```

## Key Features

- **Dual-Mode Brain & Multi-Persona UI:** Live-switch between **J.A.R.V.I.S.** (cyan), **U.L.T.R.O.N.** (crimson), **F.R.I.D.A.Y.** (emerald), **Study Coach**, or custom JSON personas.
- **Native 1-Step Controllers & 63 Tools:** Windows apps & window snapping, Spotify, WhatsApp (draft-first + confirm-to-send), direct web searches, live web intel, reminders, morning briefings, file organizer, clipboard history, sandboxed Python + matplotlib charts, Study/Error Doctor, lecture recorder (WASAPI loopback), focus guard, and Google Workspace (Gmail/Calendar).
- **Verified Desktop Vision & Set-of-Mark:** UI Automation + WinRT OCR fused into numbered `[1]..[N]` badges with stale-target rejection, scroll verification, word-boundary auto-correction, and instant abort on stop/interrupt.
- **Multi-Tier Browser Bridge:** Optional localhost-only (`127.0.0.1:8766`) Brave/Chrome MV3 extension (`extension/`) with strict extension-only CORS, CDP fallback, optional Playwright fallback, and WinRT OCR fallback.
- **Cinematic PySide6 Overlays:** Floating audio-reactive Orb (**Overdrive Crimson Eye** mode), persistent Ghost Cursor with amber `DRY-RUN` badge, glowing box/circle/arrow annotations, draggable **Visual Explainer** cards, and **Stark Command-Center HUD** (`Ctrl+Alt+H`) with telemetry, drag-and-drop file analyzer, and collapsible settings drawer.
- **Self-Learning & Second Brain:** Teach rules and corrections by voice (`learn_lesson`, synced to `memory/LEARNED.md` and hot-reloaded mid-session), store drop-in skills in `memory/skills/`, and search local Markdown notes plus optional external Obsidian vaults.
- **Built-in Camera & Voice Intelligence:** Optional local Voice ID (WeSpeaker CAM++), MediaPipe hand gestures, and webcam privacy Face Shield.
- **MCP Hub:** Connect stdio or HTTP/SSE MCP servers (presets for Composio, Zapier, GitHub, Notion, Playwright, Filesystem, Spotify).
- **Lightweight Native `Jarvis.exe`:** ~75 KB `.NET Framework` launcher with a custom Arc-Reactor icon, zero terminal window, and single-instance mutex protection.

### v5.2 Safety, Speed & Onboarding Upgrades
- **Line-Streaming DSL (`vision/dsl.py`):** Incremental newline-delimited vision commands execute immediately as each line streams in (with automatic JSON fallback and look-barrier protection before blind second clicks).
- **Host-Enforced `SafetyGate` & `DisplayFrameFence`:** Blocks password managers (`1Password`, `Bitwarden`, `KeePassXC`) and UAC prompts (`consent.exe`), guards destructive commands & Luhn card numbers, and verifies foreground window identity + process start time before acting.
- **Win32 `"JRVS"` Magic-Tag Human Takeover:** Tags every synthetic `SendInput` packet (`dwExtraInfo = 0x4A525653`) so optional `WH_MOUSE_LL` / `WH_KEYBOARD_LL` hooks ignore Jarvis's own moves while catching real human input with 3 quiet timers and double-`Esc` emergency abort.
- **Out-of-Process DPI-Aware C# UIA Helper (`scripts/UiaHelper.cs`):** Reads Windows UI Automation controls in an isolated `PER_MONITOR_AWARE_V2` process (skipping `IsPassword` fields and capping node scans) so frozen apps never hang Jarvis.
- **Annotation-Only Guide Mode & Platter Overlays:** Toggle **Guide Mode** from the tray (or call `highlight_screen` / `"show me where Export is"`) to draw click-through arrows, circles, boxes, or platters without clicking, plus `"clear annotations"`.
- **Stateful Instant Repeats:** Sub-millisecond follow-up scrolling (`"scroll down a lot"` → `"again"` → `"a little more"`).
- **PySide6 First-Run Setup Wizard (`python -m jarvis setup`):** Guided 3-step onboarding with API key provider auto-detection, mic level test, persona picker, and safety toggles.

---

## Windows Quick Start

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/vaidippatel64-rgb/OpenSky-Jarvis.git
   cd OpenSky-Jarvis
   ```
2. **Run one-command setup** (creates `.venv`, installs dependencies, copies templates, downloads offline models, builds `Jarvis.exe`, and runs `jarvis doctor`):
   ```powershell
   .\setup.bat
   ```
3. **Add your key (optional for offline mode) & launch:**
   - Open `.env` and set `GEMINI_API_KEY=` (free key from Google AI Studio) for **Gemini 4 Live**, or skip straight to local mode with Ollama (`ollama pull qwen2.5:3b`).
   - Double-click **`Jarvis.exe`** on your Desktop (or run `.\.venv\Scripts\python.exe -m jarvis`).

### Optional: Brave / Chrome Browser Bridge (`extension/`)
1. Open `brave://extensions` (or `chrome://extensions`) and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. The toolbar icon shows a green **`ON`** badge when Jarvis is running and unlocks active-tab navigation, reading, scrolling, filling, and clicking without CDP flags.

### Useful Commands
```powershell
.\.venv\Scripts\python.exe -m jarvis doctor       # Verify packages, models & config
.\.venv\Scripts\python.exe -m pytest -q           # Run full test suite
.\.venv\Scripts\python.exe scripts\build_launcher.py   # Rebuild Jarvis.exe + Desktop copy
```

---

## Privacy & Local Memory Guarantee

Your personal data **never** enters git:
- `memory/` (notes, learned lessons, browser profiles, thumbnails, clipboard history), `.env`, `config.yaml`, `mcp_servers.json`, `secrets/`, `models/`, `logs/`, and compiled `Jarvis.exe` are **all strictly gitignored**.
- Before OCR/UI text is sent to cloud models, `jarvis.security.scrubber.scrub_sensitive_text()` automatically redacts API keys, bearer tokens, OTP codes, and Luhn-valid card numbers.
- Risky actions (`close_app`, sending emails/messages, deleting, purchases) are gated by `LiveConfirmationTracker` and require explicit verbal confirmation on a new turn.
- See [SECURITY.md](SECURITY.md) for full details.

---

## Roadmap (v6.0 Ideas)

- **Daily Upgrades:** Live Caption & Action-Preview Pill · Deterministic Brave Site Profiles · Native `Jarvis.exe` Auto-Start & Undo Command · One-Click Local VLM Installer & Quota Meter · Unlock Daily Digest
- **Next-Gen Superpowers:** "Circle to Ask" Laser Overlay (`Ctrl+Alt+S`) · Multi-Tab "Arena" Comparison Matrix · Screen-Share-Invisible Teleprompter (`WDA_EXCLUDEFROMCAPTURE`) · Watch-Once Zero-LLM Ghost Macros · Live "Watch This Box" Region Sentinel · Workspace Morph Modes · Phone AirDrop/Scanner PWA Companion (via Tailscale) · Hands-Free Nod-to-Confirm & 20-20-20 Eye-Break Pulse

---

## Author

Built by an Electrical Engineering student at L.D. College of Engineering.

## License

Released under the [MIT License](LICENSE).
