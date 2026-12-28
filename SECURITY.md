# Security & Privacy Policy

Jarvis is designed as a **local-first, privacy-respecting Windows desktop assistant**.

## Local Data Boundaries
- **Personal memory (`memory/`), secrets (`.env`, `secrets/`), local config (`config.yaml`), MCP config (`mcp_servers.json`), downloaded models (`models/`), and logs (`logs/`) are strictly gitignored** and must never be committed to source control.
- `memory/_raw/` is treated as strictly read-only by Jarvis.
- Browser automation profiles (`memory/browser_profile/`, `memory/playwright_profile/`) stay exclusively on your machine.
- Screen Memory (`screen_memory.enabled`) and Phone Remote (`phone_remote.enabled`) are **OFF by default**.

## Cloud Call Protection
- Before OCR/UI mark text is sent to cloud vision models (`do_screen_task`) or returned by `read_screen_text`, `jarvis.security.scrubber.scrub_sensitive_text()` automatically redacts:
  - API keys & tokens (Google `AIza...`, OpenAI/OpenRouter `sk-...`, NVIDIA `nvapi-...`, GitHub `ghp_...`/`gho_...`, AWS `AKIA...`, Slack `xox...`, `Bearer` tokens)
  - Explicit OTP / one-time passcode / verification codes
  - Luhn-valid 13–19 digit payment card numbers
- API keys are loaded from `.env` or environment variables and are never logged or embedded in prompts.

## Desktop Action Safety Rails
- Every command plugin is classified as `SAFE`, `CONFIRM`, or `DISABLED` (`power_control` is disabled by default).
- `LiveConfirmationTracker` strips unprompted `confirmed=True` on sensitive actions in Gemini Live sessions until the user explicitly confirms on a subsequent turn.
- Dry-Run mode previews actions without clicking, scrolling, or typing.
- Interrupting via the orb, hotkey (`Ctrl+Alt+Space`), pause, or saying *"stop / leave it"* triggers `UIAutomationGuard.trigger_takeover(...)` to halt background UI tasks immediately.
- The optional Chrome/Brave MV3 extension bridge binds strictly to `127.0.0.1:8766` and rejects arbitrary web `Origin` headers with `403`.

## Remote Access Warning
If you enable `phone_remote`, **never expose raw port `8765` to the public internet**. Use your home private LAN or an encrypted private mesh VPN such as **Tailscale** (`tailscale serve`).

## Reporting a Vulnerability
Please report security issues privately via GitHub Security Advisories instead of opening a public issue.
