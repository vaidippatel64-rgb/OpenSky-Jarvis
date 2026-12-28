# Jarvis Browser Bridge (Optional MV3 Extension)

This lightweight Chrome/Brave extension connects directly to Jarvis on `http://127.0.0.1:8766` (localhost only) so Jarvis can list/switch/close tabs, read active page text, fill inputs, scroll, and click non-sensitive elements without launching a separate CDP browser window.

## 3-Step Setup

1. Open `brave://extensions` (or `chrome://extensions`) in your browser.
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select this `extension/` folder.

Jarvis automatically detects the extension within a second or two and shows `"ext": true` (`EXT: ON`) in its HUD status, and the extension toolbar icon displays a green `ON` badge when Jarvis is running. After updating or loading unpacked, click the reload (`↻`) icon on **Jarvis Browser Bridge** in `brave://extensions` or `chrome://extensions` so **On all sites** and per-site access options are unlocked (selectable or enabled by default) for DOM reading, filling, and clicking. To disable it at any time, toggle the extension off or remove it from the extensions page.
