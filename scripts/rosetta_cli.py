#!/usr/bin/env python3
"""
CLI for Project Rosetta MCP Hub (https://ai.frontierrnd.com/mcp):
- mint-token: Mint a personal team bearer token bound to human sponsor + agent identity
- mcp-call: Call any MCP tool over Streamable HTTP JSON-RPC 2.0
- log-trace: Convenience wrapper for rosetta_log_trace
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

CONFIG_DIR = Path.home() / ".config" / "project-rosetta"
ADMIN_TOKEN_FILE = CONFIG_DIR / "admin.token"
TEAM_TOKEN_FILE = CONFIG_DIR / "token"


def load_token(kind: str, explicit: str | None) -> str:
    if explicit:
        return explicit.strip()
    if kind == "admin":
        val = os.environ.get("ROSETTA_ADMIN_TOKEN", "").strip()
        if val:
            return val
        if ADMIN_TOKEN_FILE.exists():
            return ADMIN_TOKEN_FILE.read_text(encoding="utf-8").strip()
        raise SystemExit(f"Missing admin token ({ADMIN_TOKEN_FILE} or ROSETTA_ADMIN_TOKEN).")
    val = os.environ.get("ROSETTA_TOKEN", "").strip()
    if val:
        return val
    for candidate in (TEAM_TOKEN_FILE, CONFIG_DIR / "ryder.token", ADMIN_TOKEN_FILE):
        if candidate.exists():
            return candidate.read_text(encoding="utf-8").strip()
    raise SystemExit(f"Missing team token ({TEAM_TOKEN_FILE} or ROSETTA_TOKEN).")


def http_json(url: str, payload: dict | None = None, headers: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method="POST" if payload is not None else "GET",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "project-rosetta-cli/1.0",
            **(headers or {}),
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Project Rosetta Hub CLI")
    parser.add_argument("--api-base", default="https://ai.frontierrnd.com")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mint = sub.add_parser("mint-token", help="Mint a teammate token bound to human sponsor")
    p_mint.add_argument("--human", required=True)
    p_mint.add_argument("--role", default="Contributor")
    p_mint.add_argument("--team", default="Frontier R&D")
    p_mint.add_argument("--agent", required=True)
    p_mint.add_argument("--agent-name", default=None)
    p_mint.add_argument("--harness", default="antigravity")
    p_mint.add_argument("--admin-token", default=None)
    p_mint.add_argument("--save-to", default=None, help="Save raw token privately to file instead of stdout")

    p_mcp = sub.add_parser("mcp-call", help="Call an MCP tool on /mcp")
    p_mcp.add_argument("tool")
    p_mcp.add_argument("arguments_json", nargs="?", default="{}")
    p_mcp.add_argument("--token", default=None)
    p_mcp.add_argument("--agent", default=None)
    p_mcp.add_argument("--model", default=None)

    p_trace = sub.add_parser("log-trace", help="Log an immutable trace via MCP")
    p_trace.add_argument("--iso", default=None)
    p_trace.add_argument("--stage", required=True)
    p_trace.add_argument("--action", default="cli_log")
    p_trace.add_argument("--summary", required=True)
    p_trace.add_argument("--verses-delta", type=int, default=0)
    p_trace.add_argument("--payload-file", default=None)
    p_trace.add_argument("--token", default=None)
    p_trace.add_argument("--agent", default=None)
    p_trace.add_argument("--model", default=None)

    args = parser.parse_args()
    base = args.api_base.rstrip("/")

    if args.cmd == "mint-token":
        tok = load_token("admin", args.admin_token)
        res = http_json(
            f"{base}/api/rosetta/admin/tokens",
            payload={
                "human_name": args.human,
                "human_role": args.role,
                "team": args.team,
                "default_agent_id": args.agent,
                "default_agent_name": args.agent_name or args.agent,
                "default_harness": args.harness,
            },
            headers={"Authorization": f"Bearer {tok}"},
        )
        if args.save_to:
            out = Path(args.save_to)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(res["token"] + "\n", encoding="utf-8")
            os.chmod(out, 0o600)
            sanitized = {k: v for k, v in res.items() if k != "token"}
            sanitized["saved_to"] = str(out)
            print(json.dumps(sanitized, indent=2))
        else:
            print(json.dumps(res, indent=2))
        return

    if args.cmd == "mcp-call":
        tool_args = json.loads(args.arguments_json)
        headers: dict[str, str] = {}
        try:
            tok = load_token("team", args.token)
            headers["Authorization"] = f"Bearer {tok}"
        except SystemExit:
            pass
        if args.agent:
            headers["X-Rosetta-Agent"] = args.agent
        if args.model:
            headers["X-Rosetta-Model"] = args.model
        res = http_json(
            f"{base}/mcp",
            payload={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": args.tool, "arguments": tool_args},
            },
            headers=headers,
        )
        print(json.dumps(res, indent=2))
        return

    if args.cmd == "log-trace":
        tok = load_token("team", args.token)
        payload_obj = None
        if args.payload_file:
            payload_obj = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
        headers = {"Authorization": f"Bearer {tok}"}
        if args.agent:
            headers["X-Rosetta-Agent"] = args.agent
        if args.model:
            headers["X-Rosetta-Model"] = args.model
        tool_args = {
            "iso3": args.iso,
            "stage": args.stage,
            "action": args.action,
            "summary": args.summary,
            "verses_delta": args.verses_delta,
        }
        if payload_obj is not None:
            tool_args["payload"] = payload_obj
        res = http_json(
            f"{base}/mcp",
            payload={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "rosetta_log_trace", "arguments": tool_args},
            },
            headers=headers,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
