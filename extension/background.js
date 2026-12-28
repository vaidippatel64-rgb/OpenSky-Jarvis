const BRIDGE_BASE = "http://127.0.0.1:8766";
const POLL_INTERVAL_MS = 1000;
const KEEPALIVE_ALARM = "jarvis-bridge-keepalive";

const SENSITIVE_KEYWORDS = [
  "delete",
  "remove",
  "uninstall",
  "format",
  "wipe",
  "purchase",
  "buy",
  "pay",
  "checkout",
  "order",
  "add to cart",
  "send email",
  "send message",
  "submit payment",
  "sign out",
  "log out",
  "logout"
];

let polling = false;
let loopTimer = null;
let lastBadgeState = null;

function setBadge(connected) {
  if (!chrome.action || !chrome.action.setBadgeText) return;
  if (lastBadgeState === connected) return;
  lastBadgeState = connected;
  chrome.action.setBadgeText({ text: connected ? "ON" : "" });
  if (connected && chrome.action.setBadgeBackgroundColor) {
    chrome.action.setBadgeBackgroundColor({ color: "#16a34a" });
  }
}

async function postResult(id, result) {
  try {
    await fetch(`${BRIDGE_BASE}/result`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id, result })
    });
  } catch (_err) {
    // Bridge may be stopped; next poll will recover automatically.
  }
}

async function getActiveTab() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tabs && tabs.length > 0) return tabs[0];
  const anyTabs = await chrome.tabs.query({ active: true });
  return anyTabs && anyTabs.length > 0 ? anyTabs[0] : null;
}

function normalizeTab(t) {
  return {
    id: String(t.id ?? ""),
    title: String(t.title || ""),
    url: String(t.url || ""),
    active: Boolean(t.active)
  };
}

async function handleCommand(cmd) {
  const action = String(cmd.action || "");
  const args = cmd.args || {};

  if (action === "list_tabs") {
    const tabs = await chrome.tabs.query({});
    return { ok: true, tabs: tabs.map(normalizeTab) };
  }

  if (action === "switch_tab") {
    const q = String(args.query || "").trim().toLowerCase();
    const tabs = await chrome.tabs.query({});
    const hit = tabs.find(
      (t) =>
        String(t.title || "").toLowerCase().includes(q) ||
        String(t.url || "").toLowerCase().includes(q)
    );
    if (!hit) return { ok: false, error: "Tab not found." };
    await chrome.tabs.update(hit.id, { active: true });
    if (hit.windowId != null) {
      await chrome.windows.update(hit.windowId, { focused: true });
    }
    return { ok: true, tab: normalizeTab(hit) };
  }

  if (action === "close_tab") {
    const q = String(args.query || "").trim().toLowerCase();
    let hit = null;
    if (!q) {
      hit = await getActiveTab();
    } else {
      const tabs = await chrome.tabs.query({});
      hit = tabs.find(
        (t) =>
          String(t.title || "").toLowerCase().includes(q) ||
          String(t.url || "").toLowerCase().includes(q)
      );
    }
    if (!hit) return { ok: false, error: "Tab not found." };
    await chrome.tabs.remove(hit.id);
    return { ok: true, tab: normalizeTab(hit) };
  }

  if (action === "navigate") {
    const url = String(args.url || "").trim();
    const active = await getActiveTab();
    if (active && active.id != null) {
      const updated = await chrome.tabs.update(active.id, { url });
      return { ok: true, url: updated.url || url, title: updated.title || "" };
    }
    const created = await chrome.tabs.create({ url });
    return { ok: true, url: created.url || url, title: created.title || "" };
  }

  const active = await getActiveTab();
  if (!active || active.id == null) {
    return { ok: false, error: "No active browser tab." };
  }

  if (action === "read_page") {
    const query = String(args.query || "").trim().toLowerCase();
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: active.id },
      args: [query],
      func: (q) => {
        const bodyText = String((document.body && document.body.innerText) || "").trim();
        let text = bodyText;
        if (q) {
          const lines = bodyText.split(/\r?\n/).filter((ln) => ln.toLowerCase().includes(q));
          if (lines.length > 0) text = lines.slice(0, 25).join("\n");
        }
        return {
          ok: true,
          title: String(document.title || ""),
          url: String(location.href || ""),
          text: text.slice(0, 3000)
        };
      }
    });
    return result || { ok: false, error: "Empty page result." };
  }

  if (action === "scroll") {
    const direction = String(args.direction || "down").toLowerCase();
    const amount = Math.max(1, Math.min(10, Number(args.amount || 3)));
    const delta = amount * 260 * (direction === "up" ? -1 : 1);
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: active.id },
      args: [delta, direction],
      func: (dy, dir) => {
        window.scrollBy({ top: dy, behavior: "instant" });
        return { ok: true, direction: dir, scrollY: window.scrollY };
      }
    });
    return result || { ok: true, direction };
  }

  if (action === "click_element") {
    const query = String(args.query || "").trim();
    const allowSensitive = Boolean(args.allow_sensitive);
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: active.id },
      args: [query, allowSensitive, SENSITIVE_KEYWORDS],
      func: (q, allowSens, sensWords) => {
        const ql = q.toLowerCase();
        const nodes = Array.from(
          document.querySelectorAll("a, button, [role='button'], [role='link'], input[type='submit']")
        );
        const target = nodes.find((el) => {
          const rect = el.getBoundingClientRect();
          if (rect.width <= 0 || rect.height <= 0) return false;
          const label = (
            el.innerText ||
            el.getAttribute("aria-label") ||
            el.getAttribute("title") ||
            el.value ||
            ""
          ).trim().toLowerCase();
          return label && label.includes(ql);
        });
        if (!target) return { ok: false, clicked: false, query: q };
        const matchedText = String(
          target.innerText ||
            target.getAttribute("aria-label") ||
            target.getAttribute("title") ||
            target.value ||
            q
        ).trim().slice(0, 120);
        const lowerLabel = matchedText.toLowerCase();
        if (!allowSens && sensWords.some((w) => lowerLabel.includes(w))) {
          return { ok: false, clicked: false, needs_confirmation: true, text: matchedText };
        }
        target.click();
        return { ok: true, clicked: true, text: matchedText, url: String(location.href || "") };
      }
    });
    return result || { ok: false, clicked: false, query };
  }

  if (action === "fill_input") {
    const query = String(args.query || "").trim();
    const text = String(args.text || "");
    const pressEnter = Boolean(args.press_enter);
    const [{ result }] = await chrome.scripting.executeScript({
      target: { tabId: active.id },
      args: [query, text, pressEnter],
      func: (q, value, submit) => {
        const ql = q.toLowerCase();
        const inputs = Array.from(
          document.querySelectorAll("input, textarea, [contenteditable='true']")
        );
        const visible = inputs.filter((el) => {
          const r = el.getBoundingClientRect();
          return r.width > 0 && r.height > 0;
        });
        let el = null;
        if (ql) {
          el = visible.find((node) => {
            const hay = [
              node.getAttribute("placeholder"),
              node.getAttribute("aria-label"),
              node.getAttribute("name"),
              node.getAttribute("title"),
              node.id
            ]
              .filter(Boolean)
              .join(" ")
              .toLowerCase();
            return hay.includes(ql);
          });
        }
        if (!el) {
          el = visible.find((node) => node.getAttribute("type") === "search") || visible[0] || null;
        }
        if (!el) return { ok: false, filled: false, query: q };
        el.focus();
        if (el.isContentEditable) {
          el.textContent = value;
        } else {
          el.value = value;
        }
        el.dispatchEvent(new Event("input", { bubbles: true }));
        el.dispatchEvent(new Event("change", { bubbles: true }));
        if (submit) {
          el.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", code: "Enter", bubbles: true }));
          if (el.form && typeof el.form.requestSubmit === "function") {
            el.form.requestSubmit();
          }
        }
        return { ok: true, filled: true, submitted: submit, query: q };
      }
    });
    return result || { ok: false, filled: false, query };
  }

  return { ok: false, error: `Unknown action: ${action}` };
}

async function pollOnce() {
  if (polling) return;
  polling = true;
  try {
    const resp = await fetch(`${BRIDGE_BASE}/poll`, { cache: "no-store" });
    if (!resp.ok) {
      setBadge(false);
      return;
    }
    setBadge(true);
    const cmd = await resp.json();
    if (!cmd || cmd.idle || !cmd.id) return;
    let result;
    try {
      result = await handleCommand(cmd);
    } catch (err) {
      result = { ok: false, error: String(err && err.message ? err.message : err) };
    }
    await postResult(cmd.id, result);
  } catch (_err) {
    setBadge(false);
    // Jarvis may not be running yet; stay quiet.
  } finally {
    polling = false;
  }
}

function startLoop() {
  chrome.alarms.create(KEEPALIVE_ALARM, { periodInMinutes: 0.5 });
  if (!loopTimer) {
    loopTimer = setInterval(pollOnce, POLL_INTERVAL_MS);
  }
  pollOnce();
}

chrome.runtime.onInstalled.addListener(startLoop);
chrome.runtime.onStartup.addListener(startLoop);
if (chrome.action && chrome.action.onClicked) {
  chrome.action.onClicked.addListener(() => pollOnce());
}
chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm && alarm.name === KEEPALIVE_ALARM) {
    pollOnce();
  }
});

startLoop();
