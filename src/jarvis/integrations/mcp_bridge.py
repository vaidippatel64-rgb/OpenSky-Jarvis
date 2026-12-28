"""Stdlib + HTTP/SSE JSON-RPC 2.0 MCP bridge manager with 150+ app presets."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env_tokens(raw: str) -> str:
    return _ENV_VAR_RE.sub(lambda m: os.environ.get(m.group(1), ""), raw or "")


MCP_SERVER_PRESETS: dict[str, dict[str, Any]] = {
    "composio": {
        "description": "Composio MCP hub connecting 150+ apps (Gmail, Slack, Notion, GitHub, Linear, Jira, etc.).",
        "transport": "http",
        "url": "${COMPOSIO_MCP_URL}",
        "headers": {"Authorization": "Bearer ${COMPOSIO_API_KEY}"},
        "default_risk": "confirm",
    },
    "zapier": {
        "description": "Zapier MCP connecting thousands of cloud apps and Zaps.",
        "transport": "http",
        "url": "${ZAPIER_MCP_URL}",
        "headers": {"Authorization": "Bearer ${ZAPIER_MCP_TOKEN}"},
        "default_risk": "confirm",
    },
    "github": {
        "description": "Official GitHub MCP server for repos, issues, and PRs.",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-github"],
        "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_TOKEN}"},
        "default_risk": "confirm",
    },
    "notion": {
        "description": "Official Notion MCP server for pages and databases.",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@notionhq/notion-mcp-server"],
        "env": {"NOTION_TOKEN": "${NOTION_TOKEN}"},
        "default_risk": "confirm",
    },
    "playwright": {
        "description": "Playwright MCP browser automation server.",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@playwright/mcp@latest"],
        "env": {},
        "default_risk": "confirm",
    },
    "filesystem": {
        "description": "Local filesystem MCP server (browse/read allowed folders).",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
        "env": {},
        "default_risk": "confirm",
    },
    "spotify": {
        "description": "Spotify MCP server using official Spotify Web API credentials.",
        "transport": "stdio",
        "command": "npx",
        "args": ["-y", "spotify-mcp-server"],
        "env": {
            "SPOTIFY_CLIENT_ID": "${SPOTIFY_CLIENT_ID}",
            "SPOTIFY_CLIENT_SECRET": "${SPOTIFY_CLIENT_SECRET}",
        },
        "default_risk": "safe",
    },
}


@dataclass(frozen=True)
class MCPServerConfig:
    name: str
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    default_risk: str = "confirm"  # confirm | safe
    enabled: bool = True
    transport: str = "stdio"  # stdio | http
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)


def _parse_mcp_http_body(resp: httpx.Response) -> dict[str, Any]:
    ctype = str(resp.headers.get("content-type") or "").lower()
    text = (resp.text or "").strip()
    if "text/event-stream" in ctype or text.startswith("event:") or text.startswith("data:"):
        last_obj: dict[str, Any] = {}
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("data:"):
                continue
            payload = stripped[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    last_obj = parsed
            except json.JSONDecodeError:
                continue
        if not last_obj:
            raise RuntimeError("Empty SSE response from remote MCP server.")
        return last_obj
    parsed = resp.json()
    if not isinstance(parsed, dict):
        raise RuntimeError("Remote MCP response must be a JSON object.")
    return parsed


class MCPHttpClient:
    """Synchronous JSON-RPC 2.0 HTTP/SSE client for remote MCP servers (Composio/Zapier)."""

    def __init__(
        self,
        config: MCPServerConfig,
        timeout: float = 15.0,
        *,
        http_post: Any = None,
    ) -> None:
        self._cfg = config
        self._timeout = max(1.0, float(timeout))
        self._http_post = http_post or httpx.post
        self._lock = threading.Lock()
        self._next_id = 1
        self._initialized = False

    def _build_url_and_headers(self) -> tuple[str, dict[str, str]]:
        url = _expand_env_tokens(self._cfg.url).strip()
        if not url:
            raise RuntimeError(
                f"MCP HTTP server '{self._cfg.name}' has no URL configured (check env vars or mcp_servers.json)."
            )
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        for k, v in self._cfg.headers.items():
            expanded = _expand_env_tokens(str(v)).strip()
            # Skip empty Bearer/token headers when env var isn't set.
            if not expanded or expanded.lower() in ("bearer", "token"):
                continue
            headers[str(k)] = expanded
        return (url, headers)

    def _send_and_recv_locked(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        is_notification: bool = False,
    ) -> dict[str, Any]:
        url, headers = self._build_url_and_headers()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        if not is_notification:
            payload["id"] = self._next_id
            self._next_id += 1
        resp = self._http_post(url, headers=headers, json=payload, timeout=self._timeout)
        resp.raise_for_status()
        if is_notification or not (getattr(resp, "text", "") or "").strip():
            return {}
        data = _parse_mcp_http_body(resp)
        if "error" in data:
            raise RuntimeError(f"MCP HTTP error: {data['error']}")
        return dict(data.get("result") or {})

    def _initialize_locked(self) -> None:
        if self._initialized:
            return
        self._send_and_recv_locked(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "jarvis-desktop", "version": "0.5.0"},
            },
        )
        try:
            self._send_and_recv_locked("notifications/initialized", {}, is_notification=True)
        except Exception:
            pass
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        with self._lock:
            self._initialize_locked()
            res = self._send_and_recv_locked("tools/list", {})
            return list(res.get("tools") or [])

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._initialize_locked()
            return self._send_and_recv_locked(
                "tools/call",
                {"name": tool_name, "arguments": dict(arguments or {})},
            )

    def close(self) -> None:
        with self._lock:
            self._initialized = False


class MCPStdioClient:
    """Minimal synchronous JSON-RPC 2.0 stdio MCP client with safe timeouts."""

    def __init__(self, config: MCPServerConfig, timeout: float = 12.0) -> None:
        self._cfg = config
        self._timeout = max(1.0, float(timeout))
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._initialized = False

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = os.environ.copy()
        for k, v in self._cfg.env.items():
            env[str(k)] = _expand_env_tokens(str(v))
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [self._cfg.command, *self._cfg.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=flags,
        )
        self._initialized = False
        return self._proc

    def _send_and_recv_locked(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        is_notification: bool = False,
    ) -> dict[str, Any]:
        proc = self._ensure_started_locked()
        assert proc.stdin is not None and proc.stdout is not None
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        req_id: int | None = None
        if not is_notification:
            req_id = self._next_id
            self._next_id += 1
            payload["id"] = req_id

        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()
        if is_notification:
            return {}

        result_holder: list[str] = []

        def _read_line() -> None:
            assert proc.stdout is not None
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                line = line.strip()
                if not line:
                    continue
                result_holder.append(line)
                try:
                    obj = json.loads(line)
                    if obj.get("id") == req_id:
                        break
                except json.JSONDecodeError:
                    continue

        reader = threading.Thread(target=_read_line, daemon=True)
        reader.start()
        reader.join(timeout=self._timeout)
        if reader.is_alive():
            self.close_unlocked()
            raise TimeoutError(f"MCP server '{self._cfg.name}' timed out on {method}.")
        if not result_holder:
            raise RuntimeError(f"MCP server '{self._cfg.name}' closed stdout unexpectedly.")
        last = json.loads(result_holder[-1])
        if "error" in last:
            raise RuntimeError(f"MCP error: {last['error']}")
        return dict(last.get("result") or {})

    def _initialize_locked(self) -> None:
        if self._initialized:
            return
        self._send_and_recv_locked(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "jarvis-desktop", "version": "0.5.0"},
            },
        )
        self._send_and_recv_locked("notifications/initialized", {}, is_notification=True)
        self._initialized = True

    def list_tools(self) -> list[dict[str, Any]]:
        with self._lock:
            self._initialize_locked()
            res = self._send_and_recv_locked("tools/list", {})
            return list(res.get("tools") or [])

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._initialize_locked()
            return self._send_and_recv_locked(
                "tools/call",
                {"name": tool_name, "arguments": dict(arguments or {})},
            )

    def close_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        self._initialized = False
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            self.close_unlocked()


class MCPBridgeManager:
    """Loads mcp_servers.json, manages stdio & HTTP/SSE MCP clients, and exposes app presets."""

    def __init__(self, config_path: Path | None = None) -> None:
        self._path = Path(config_path) if config_path else Path("mcp_servers.json")
        self._lock = threading.Lock()
        self._configs: dict[str, MCPServerConfig] = {}
        self._clients: dict[str, MCPStdioClient | MCPHttpClient] = {}
        self.reload()

    def ensure_config_exists(self) -> None:
        if not self._path.exists():
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps({"servers": {}}, indent=2) + "\n", encoding="utf-8")

    def reload(self) -> list[str]:
        self.close()
        self.ensure_config_exists()
        loaded: dict[str, MCPServerConfig] = {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            servers = data.get("servers", {}) if isinstance(data, dict) else {}
            if isinstance(servers, dict):
                for name, raw in servers.items():
                    if not isinstance(raw, dict):
                        continue
                    has_url = bool(raw.get("url"))
                    has_cmd = bool(raw.get("command"))
                    if not has_url and not has_cmd:
                        continue
                    transport = str(raw.get("transport") or ("http" if has_url and not has_cmd else "stdio")).strip().lower()
                    if transport not in ("stdio", "http"):
                        transport = "http" if has_url and not has_cmd else "stdio"
                    risk = str(raw.get("default_risk") or "confirm").strip().lower()
                    if risk not in ("confirm", "safe"):
                        risk = "confirm"
                    loaded[str(name)] = MCPServerConfig(
                        name=str(name),
                        command=str(raw.get("command") or ""),
                        args=[str(a) for a in (raw.get("args") or [])],
                        env={str(k): str(v) for k, v in (raw.get("env") or {}).items()},
                        default_risk=risk,
                        enabled=bool(raw.get("enabled", True)),
                        transport=transport,
                        url=str(raw.get("url") or ""),
                        headers={str(k): str(v) for k, v in (raw.get("headers") or {}).items()},
                    )
        except Exception as exc:
            logger.warning("Could not parse %s: %s", self._path, exc)
        with self._lock:
            self._configs = loaded
        return list(loaded.keys())

    def list_presets(self) -> list[dict[str, Any]]:
        return [
            {
                "preset": name,
                "transport": spec["transport"],
                "description": spec["description"],
                "default_risk": spec.get("default_risk", "confirm"),
            }
            for name, spec in MCP_SERVER_PRESETS.items()
        ]

    def add_preset(
        self,
        preset_name: str,
        *,
        server_name: str = "",
        url: str = "",
        enabled: bool = True,
        default_risk: str = "",
    ) -> dict[str, Any]:
        key = (preset_name or "").strip().lower()
        if key not in MCP_SERVER_PRESETS:
            raise KeyError(
                f"Unknown MCP preset '{preset_name}'. Available: {', '.join(MCP_SERVER_PRESETS)}."
            )
        template = MCP_SERVER_PRESETS[key]
        target_name = (server_name or key).strip()
        risk = (default_risk or str(template.get("default_risk") or "confirm")).strip().lower()
        if risk not in ("confirm", "safe"):
            risk = "confirm"

        entry: dict[str, Any] = {
            "transport": template["transport"],
            "default_risk": risk,
            "enabled": bool(enabled),
        }
        if template["transport"] == "http":
            entry["url"] = (url or template.get("url") or "").strip()
            entry["headers"] = dict(template.get("headers") or {})
        else:
            entry["command"] = str(template.get("command") or "")
            entry["args"] = list(template.get("args") or [])
            entry["env"] = dict(template.get("env") or {})

        self.ensure_config_exists()
        try:
            raw_cfg = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(raw_cfg, dict):
                raw_cfg = {"servers": {}}
        except Exception:
            raw_cfg = {"servers": {}}
        servers = raw_cfg.setdefault("servers", {})
        if not isinstance(servers, dict):
            servers = {}
            raw_cfg["servers"] = servers
        servers[target_name] = entry

        serialized = json.dumps(raw_cfg, indent=2) + "\n"
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".mcp_", suffix=".tmp", dir=str(self._path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(serialized)
            os.replace(tmp_name, self._path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        self.reload()
        return {"name": target_name, "preset": key, **entry}

    def list_servers(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "name": c.name,
                    "transport": c.transport,
                    "command": c.command,
                    "url": c.url,
                    "enabled": c.enabled,
                    "default_risk": c.default_risk,
                }
                for c in self._configs.values()
            ]

    def _get_client(self, server_name: str) -> tuple[MCPServerConfig, MCPStdioClient | MCPHttpClient]:
        with self._lock:
            cfg = self._configs.get(server_name)
            if cfg is None or not cfg.enabled:
                raise KeyError(f"MCP server '{server_name}' not configured or disabled.")
            client = self._clients.get(server_name)
            if client is None:
                client = MCPHttpClient(cfg) if cfg.transport == "http" else MCPStdioClient(cfg)
                self._clients[server_name] = client
            return (cfg, client)

    def get_risk(self, server_name: str) -> str:
        with self._lock:
            cfg = self._configs.get(server_name)
            return cfg.default_risk if cfg is not None else "confirm"

    def list_tools(self, server_name: str | None = None) -> dict[str, list[dict[str, Any]]]:
        with self._lock:
            names = [server_name] if server_name else [k for k, v in self._configs.items() if v.enabled]
        out: dict[str, list[dict[str, Any]]] = {}
        for name in names:
            if not name:
                continue
            _cfg, client = self._get_client(name)
            out[name] = client.list_tools()
        return out

    def call_tool(self, server_name: str, tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        _cfg, client = self._get_client(server_name)
        return client.call_tool(tool_name, arguments)

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for client in clients:
            try:
                client.close()
            except Exception:
                pass
