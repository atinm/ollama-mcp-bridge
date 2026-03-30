"""MCP Server Management"""

import json
import sys
from pathlib import Path
from typing import List, Dict
from contextlib import AsyncExitStack
import os
import httpx
from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamablehttp_client
from .utils import expand_dict_env_vars, get_ollama_proxy_timeout_config


def _normalize_transport_headers(headers: dict | None) -> dict:
    if not headers:
        return {}
    authorization = next((value for key, value in headers.items() if key.lower() == "authorization"), None)
    normalized = {key: value for key, value in headers.items() if key.lower() != "authorization"}
    if authorization:
        normalized["Authorization"] = authorization
    return normalized


class MCPManager:
    """Manager for MCP servers, handling tool definitions and session management."""

    def __init__(self, ollama_url: str = "http://localhost:11434", system_prompt: str = None):
        """Initialize MCP Manager

        Args:
            ollama_url: URL of the Ollama server
        """
        self.sessions: Dict[str, ClientSession] = {}
        self.all_tools: List[dict] = []
        self.exit_stack = AsyncExitStack()
        self.ollama_url = ollama_url
        # Optional system prompt that can be prepended to messages
        self.system_prompt = system_prompt
        is_set, timeout_seconds = get_ollama_proxy_timeout_config()
        self.http_client = httpx.AsyncClient(timeout=timeout_seconds) if is_set else httpx.AsyncClient()

    async def load_servers(self, config_path: str):
        """Load and connect to all MCP servers from config"""
        config_dir = os.path.dirname(os.path.abspath(config_path))
        try:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse config file '{config_path}': {e}")
            raise ValueError(f"Invalid JSON in config file '{config_path}': {e}") from e
        except FileNotFoundError:
            logger.error(f"Config file not found: {config_path}")
            raise

        if "mcpServers" not in config:
            logger.error(f"Config file '{config_path}' missing 'mcpServers' key")
            raise ValueError(f"Config file '{config_path}' missing 'mcpServers' key")

        await self.load_servers_from_dict(config, config_dir)

    async def load_servers_from_dict(self, config: dict, config_dir: str | Path | None = None):
        """Load and connect to MCP servers from an in-memory config dict."""
        if "mcpServers" not in config:
            raise ValueError("MCP config missing 'mcpServers' key")

        resolved_dir = os.fspath(config_dir) if config_dir is not None else os.getcwd()
        for name, server_config in config["mcpServers"].items():
            resolved_config = dict(server_config)
            resolved_config["cwd"] = resolved_dir
            await self._connect_server(name, resolved_config)

    def has_tool(self, tool_name: str) -> bool:
        """Return True when this manager exposes the given fully-qualified tool name."""
        return any(tool["function"]["name"] == tool_name for tool in self.all_tools)

    async def connect_server(self, name: str, config: dict):
        """Connect to a single MCP server."""
        await self._connect_server(name, config)

    @staticmethod
    def _qualified_tool_name(server_name: str, tool_name: str) -> str:
        return f"{server_name}.{tool_name}"

    def _register_tool(self, server_name: str, tool) -> dict:
        colliding_tools = [existing for existing in self.all_tools if existing["original_name"] == tool.name]

        if colliding_tools:
            for existing in colliding_tools:
                existing["function"]["name"] = self._qualified_tool_name(existing["server"], existing["original_name"])
            exposed_name = self._qualified_tool_name(server_name, tool.name)
        else:
            exposed_name = tool.name

        tool_def = {
            "type": "function",
            "function": {
                "name": exposed_name,
                "description": tool.description,
                "parameters": tool.inputSchema,
            },
            "server": server_name,
            "original_name": tool.name,
        }
        self.all_tools.append(tool_def)
        return tool_def

    async def _connect_server(self, name: str, config: dict):
        """Connect to a single MCP server"""
        server_stack = AsyncExitStack()

        async def _safe_close_stack() -> None:
            try:
                await server_stack.aclose()
            except BaseException as close_error:
                # Some transports can raise ExceptionGroup/RuntimeError while unwinding
                # after a failed connect; avoid crashing startup because of cleanup.
                logger.debug(f"Error cleaning up failed connection for '{name}': {close_error}")

        try:
            # Validate toolFilter configuration if present
            tool_filter = config.get("toolFilter", {})
            if tool_filter:
                mode = tool_filter.get("mode", "include")
                if mode not in ["include", "exclude"]:
                    logger.error(
                        f"Invalid toolFilter mode '{mode}' for server '{name}'. Must be 'include' or 'exclude'."
                    )
                    sys.exit(1)

            # Expand env vars
            cwd = config.get("cwd", os.getcwd())
            config = expand_dict_env_vars(config, cwd)

            if "command" in config:
                params = StdioServerParameters(
                    command=config["command"], args=config.get("args", []), env=config.get("env"), cwd=config.get("cwd")
                )
                transport = await server_stack.enter_async_context(stdio_client(params))
                read, write = transport
            elif "url" in config:
                url = config["url"]
                headers = _normalize_transport_headers(config.get("headers", {}))

                logger.info(
                    "Connecting MCP server '{}' url={} header_keys={} has_authorization={}",
                    name,
                    url,
                    list(headers.keys()),
                    isinstance(headers.get("Authorization"), str) and len(headers["Authorization"]) > 0,
                )

                # Determine connection type by URL suffix or default to StreamableHTTP
                if url.rstrip("/").endswith("/sse"):
                    transport = await server_stack.enter_async_context(sse_client(url=url, headers=headers))
                    read, write = transport
                else:
                    # Default to StreamableHTTP if not explicitly /sse
                    transport = await server_stack.enter_async_context(streamablehttp_client(url=url, headers=headers))
                    # streamablehttp_client yields (read, write, get_session_id)
                    read, write, _ = transport
            else:
                raise ValueError(f"Invalid MCP server config for '{name}': must have 'command' or 'url'")

            session = await server_stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self.sessions[name] = session
            meta = await session.list_tools()

            # Apply tool filtering if configured
            tool_filter = config.get("toolFilter", {})
            filter_mode = tool_filter.get("mode", "include")
            filter_tools = tool_filter.get("tools", [])

            all_tool_names = [tool.name for tool in meta.tools]
            filtered_tools = []
            found_tools = []
            missing_tools = []
            excluded_tools = []

            if filter_tools:
                if filter_mode == "include":
                    # Include mode: only add tools in the filter list
                    for tool in meta.tools:
                        if tool.name in filter_tools:
                            filtered_tools.append(tool)
                            found_tools.append(tool.name)
                    # Track which filter tools were not found
                    missing_tools = [t for t in filter_tools if t not in all_tool_names]
                elif filter_mode == "exclude":
                    # Exclude mode: add all tools except those in the filter list
                    for tool in meta.tools:
                        if tool.name not in filter_tools:
                            filtered_tools.append(tool)
                        else:
                            excluded_tools.append(tool.name)
            else:
                # No filter or empty filter list: add all tools
                filtered_tools = list(meta.tools)

            # Add filtered tools to the manager.
            registered_tool_defs = [self._register_tool(name, tool) for tool in filtered_tools]

            # Transfer ownership of the server stack to the main exit stack
            self.exit_stack.push_async_callback(server_stack.pop_all().aclose)

            # Log connection results with filtering information
            if filter_tools:
                if filter_mode == "include":
                    logger.info(
                        f"Connected to '{name}' with {len(filtered_tools)}/{len(meta.tools)} tools "
                        f"({len(meta.tools) - len(filtered_tools)} filtered)"
                    )
                    if found_tools:
                        logger.info(f"Server '{name}': enabled tools [{', '.join(found_tools)}]")
                    if missing_tools:
                        logger.warning(f"Server '{name}': tools not found in filter [{', '.join(missing_tools)}]")
                elif filter_mode == "exclude":
                    logger.info(
                        f"Connected to '{name}' with {len(filtered_tools)}/{len(meta.tools)} tools "
                        f"({len(excluded_tools)} excluded)"
                    )
                    if excluded_tools:
                        logger.info(f"Server '{name}': excluded tools [{', '.join(excluded_tools)}]")
            else:
                all_tool_names_list = [tool["function"]["name"] for tool in registered_tool_defs]
                logger.info(f"Connected to '{name}' with {len(meta.tools)} tools")
                if all_tool_names_list:
                    logger.info(f"Server '{name}': available tools [{', '.join(all_tool_names_list)}]")

        except (SystemExit, KeyboardInterrupt):
            await _safe_close_stack()
            raise

        except BaseException as e:
            # This may include CancelledError depending on runtime.
            logger.error(f"Failed to connect to MCP server '{name}': {repr(e)}")
            await _safe_close_stack()

    async def call_tool(self, tool_name: str, arguments: dict):
        """Call a specific tool by name with provided arguments."""
        tool_info = next((t for t in self.all_tools if t["function"]["name"] == tool_name), None)
        if not tool_info:
            raise ValueError(f"Tool {tool_name} not found")
        server_name = tool_info["server"]
        original_name = tool_info["original_name"]
        session = self.sessions[server_name]

        try:
            result = await session.call_tool(original_name, arguments)

            # Defensive extraction of tool result content
            if not result or not hasattr(result, "content"):
                logger.warning(f"Tool {tool_name} returned unexpected result structure: {result}")
                return f"Tool returned an unexpected response format: {str(result)}"

            if not result.content or len(result.content) == 0:
                logger.warning(f"Tool {tool_name} returned empty content")
                return "Tool returned no content"

            # Try to extract text from the first content item
            first_content = result.content[0]

            # Check for 'text' attribute (standard)
            if hasattr(first_content, "text"):
                return first_content.text

            # Fallback: check for other common attributes
            if hasattr(first_content, "data"):
                content = first_content.data
                return json.dumps(content) if isinstance(content, (dict, list)) else str(content)

            if hasattr(first_content, "value"):
                content = first_content.value
                return json.dumps(content) if isinstance(content, (dict, list)) else str(content)

            # Last resort: stringify the content item
            logger.warning(f"Tool {tool_name} content has unexpected structure: {first_content}")
            return str(first_content)

        except Exception as e:
            # Catch validation errors from MCP protocol layer (e.g., Pydantic errors from malformed JSON)
            error_type = type(e).__name__
            error_msg = str(e)
            logger.error(f"Tool {tool_name} execution failed: {error_type}: {error_msg}")

            # Return a formatted error message that the LLM can understand
            return f"Error executing tool: {error_type}: {error_msg}"

    async def cleanup(self):
        """Cleanup all sessions and close HTTP client."""
        await self.http_client.aclose()
        await self.exit_stack.aclose()
