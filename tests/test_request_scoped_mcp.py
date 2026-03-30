import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ollama_mcp_bridge.mcp_manager import MCPManager
from ollama_mcp_bridge.proxy_service import ProxyService, RequestScopedMCPManager


def test_register_tool_uses_plain_names_until_collision():
    manager = MCPManager()

    manager._register_tool(
        "breeze",
        SimpleNamespace(name="analyze_disk_usage", description="Analyze disk", inputSchema={"type": "object"}),
    )
    manager._register_tool(
        "breeze",
        SimpleNamespace(name="query_devices", description="Query devices", inputSchema={"type": "object"}),
    )
    manager._register_tool(
        "other",
        SimpleNamespace(name="analyze_disk_usage", description="Analyze disk other", inputSchema={"type": "object"}),
    )

    assert [tool["function"]["name"] for tool in manager.all_tools] == [
        "breeze.analyze_disk_usage",
        "query_devices",
        "other.analyze_disk_usage",
    ]


@pytest.mark.anyio
async def test_resolve_request_mcp_manager_uses_overlay_for_request_servers(monkeypatch):
    base_manager = MCPManager(system_prompt="Base prompt")
    base_manager.all_tools = [
        {
            "type": "function",
            "function": {
                "name": "static.echo",
                "description": "static tool",
                "parameters": {"type": "object"},
            },
        }
    ]
    base_manager.max_tool_rounds = 3

    loaded_servers = []

    async def fake_connect_server(self, name, config):
        loaded_servers.append((name, config))
        self.all_tools = [
            {
                "type": "function",
                "function": {
                    "name": "breeze.lookup",
                    "description": "dynamic tool",
                    "parameters": {"type": "object"},
                },
            }
        ]

    monkeypatch.setattr(MCPManager, "connect_server", fake_connect_server)

    proxy_service = ProxyService(base_manager)
    payload = {
        "model": "qwen3:8b",
        "messages": [{"role": "user", "content": "hello"}],
        "mcp": {
            "servers": {
                "breeze": {
                    "url": "http://example.invalid/mcp",
                    "headers": {"Authorization": "Bearer token"},
                }
            }
        },
    }

    manager = await proxy_service._resolve_request_mcp_manager(payload)

    assert isinstance(manager, RequestScopedMCPManager)
    assert loaded_servers == [
        (
            "breeze",
            {
                "url": "http://example.invalid/mcp",
                "headers": {"Authorization": "Bearer token"},
            },
        )
    ]
    assert [tool["function"]["name"] for tool in manager.all_tools] == [
        "static.echo",
        "breeze.lookup",
    ]


@pytest.mark.anyio
async def test_non_streaming_chat_removes_request_mcp_before_forward(monkeypatch):
    base_manager = MCPManager()
    base_manager.all_tools = []

    proxy_service = ProxyService(base_manager)

    async def fake_health(_url):
        return True

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"message": {"content": "ok"}}

    forwarded_payloads = []

    async def fake_post(url, json=None):
        forwarded_payloads.append((url, json))
        return FakeResponse()

    async def fake_resolve(payload):
        assert "mcp" in payload
        return base_manager

    monkeypatch.setattr("ollama_mcp_bridge.proxy_service.check_ollama_health_async", fake_health)
    monkeypatch.setattr(proxy_service.http_client, "post", fake_post)
    monkeypatch.setattr(proxy_service, "_resolve_request_mcp_manager", fake_resolve)

    result = await proxy_service.proxy_chat_with_tools(
        {
            "model": "qwen3:8b",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
            "mcp": {
                "servers": {
                    "breeze": {
                        "url": "http://example.invalid/mcp",
                        "headers": {"Authorization": "Bearer token"},
                    }
                }
            },
        }
    )

    assert result == {"message": {"content": "ok"}}
    assert len(forwarded_payloads) == 1
    _, forwarded_json = forwarded_payloads[0]
    assert "mcp" not in forwarded_json
    assert forwarded_json["model"] == "qwen3:8b"
