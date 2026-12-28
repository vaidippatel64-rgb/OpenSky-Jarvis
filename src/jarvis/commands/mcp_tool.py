"""MCP Plugin Bridge command plugin."""

from __future__ import annotations

import json
import logging
from typing import Any

from jarvis.commands.base import (
    CommandPattern,
    CommandPlugin,
    CommandResult,
    CommandSpec,
    RiskLevel,
)
from jarvis.integrations.mcp_bridge import MCPBridgeManager

logger = logging.getLogger(__name__)


class MCPBridgePlugin(CommandPlugin):
    """Connects Jarvis to any external MCP stdio server configured in mcp_servers.json."""

    def __init__(self, manager: MCPBridgeManager) -> None:
        self._manager = manager
        self._spec = CommandSpec(
            name="mcp_bridge",
            description=(
                "Connect external MCP servers (stdio or remote HTTP/SSE like Composio/Zapier for 150+ apps), "
                "manage presets, list tools, or call an MCP tool. External MCP calls require verbal confirmation "
                "(confirmed=true) unless marked safe in mcp_servers.json."
            ),
            risk=RiskLevel.SAFE,
            parameters={
                "action": "'list_servers', 'list_tools', 'call_tool', 'list_presets', 'add_preset', or 'reload'.",
                "server": "Server name from mcp_servers.json.",
                "preset": "Preset name for add_preset (e.g. 'composio', 'zapier', 'github', 'notion', 'playwright', 'filesystem', 'spotify').",
                "url": "Optional remote MCP HTTP endpoint URL for HTTP presets like composio or zapier.",
                "tool": "Tool name to invoke for 'call_tool'.",
                "args_json": "JSON object string of arguments for 'call_tool'.",
                "confirmed": "Boolean; required true after verbal confirmation for confirm-risk MCP tools.",
            },
            examples=["list MCP servers", "reload MCP config"],
        )

    @property
    def spec(self) -> CommandSpec:
        return self._spec

    @property
    def patterns(self) -> list[CommandPattern]:
        return []

    def execute(self, args: dict[str, Any]) -> CommandResult:
        action = str(args.get("action") or "list_servers").strip().lower()
        server = str(args.get("server") or "").strip()

        if action == "reload":
            names = self._manager.reload()
            return CommandResult(
                success=True,
                spoken_response=f"Reloaded MCP config with {len(names)} server(s), sir.",
                data={"servers": names},
            )

        if action == "list_presets":
            presets = self._manager.list_presets()
            names = ", ".join(p["preset"] for p in presets)
            return CommandResult(
                success=True,
                spoken_response=f"Available MCP presets: {names}, sir.",
                data={"presets": presets},
            )

        if action == "add_preset":
            preset = str(args.get("preset") or server or "").strip().lower()
            url = str(args.get("url") or "").strip()
            if not preset:
                return CommandResult(
                    success=False,
                    spoken_response="Which MCP preset should I add, sir? (e.g. composio, zapier, github, notion).",
                )
            try:
                added = self._manager.add_preset(preset, server_name=server or preset, url=url)
            except Exception as exc:
                return CommandResult(success=False, spoken_response=f"Couldn't add MCP preset: {exc}")
            return CommandResult(
                success=True,
                spoken_response=f"Added MCP preset '{added['name']}' to mcp_servers.json, sir.",
                data={"server": added},
            )

        if action == "list_servers":
            servers = self._manager.list_servers()
            if not servers:
                return CommandResult(
                    success=True,
                    spoken_response="No external MCP servers are configured yet in mcp_servers.json, sir.",
                    data={"servers": []},
                )
            names = ", ".join(s["name"] for s in servers)
            return CommandResult(
                success=True,
                spoken_response=f"Configured MCP servers: {names}, sir.",
                data={"servers": servers},
            )

        if action == "list_tools":
            try:
                tools = self._manager.list_tools(server or None)
            except Exception as exc:
                return CommandResult(success=False, spoken_response=f"Couldn't query MCP tools, sir: {exc}")
            total = sum(len(v) for v in tools.values())
            return CommandResult(
                success=True,
                spoken_response=f"Discovered {total} MCP tool(s) across {len(tools)} server(s), sir.",
                data={"tools": tools},
            )

        if action == "call_tool":
            tool_name = str(args.get("tool") or "").strip()
            if not server or not tool_name:
                return CommandResult(success=False, spoken_response="Specify both server and tool name for mcp_bridge, sir.")
            if self._manager.get_risk(server) != "safe" and args.get("confirmed") is not True:
                prompt = f"Shall I run MCP tool '{tool_name}' on server '{server}', sir?"
                return CommandResult(
                    success=False,
                    spoken_response=prompt,
                    data={
                        "needs_confirmation": True,
                        "prompt": prompt,
                        "instruction": "Ask the user verbally first, then re-call mcp_bridge with confirmed=true.",
                    },
                )
            raw_args = args.get("args_json")
            if isinstance(raw_args, dict):
                call_args = raw_args
            elif isinstance(raw_args, str) and raw_args.strip():
                try:
                    call_args = json.loads(raw_args)
                except json.JSONDecodeError as exc:
                    return CommandResult(success=False, spoken_response=f"Invalid args_json: {exc.msg}")
            else:
                call_args = {}
            try:
                result = self._manager.call_tool(server, tool_name, call_args)
            except Exception as exc:
                logger.warning("MCP tool %s.%s failed: %s", server, tool_name, exc)
                return CommandResult(success=False, spoken_response=f"MCP call failed, sir: {exc}")
            return CommandResult(
                success=True,
                spoken_response=f"Completed MCP tool '{tool_name}' on {server}, sir.",
                data={"result": result},
            )

        return CommandResult(success=False, spoken_response="Unknown mcp_bridge action, sir.")
