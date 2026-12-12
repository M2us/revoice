"""MCP server: the same operations as tools, with the same answers."""
import asyncio
import json

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from conftest import FIX, SAMPLES
from revoice import ops
from revoice.mcp_server import build_server


def test_mcp_lists_all_ops():
    """Every operation is a tool with the same name."""
    tools = asyncio.run(build_server().list_tools())
    assert {t.name for t in tools} == set(ops.OPS)


def test_mcp_call_status(tmp_path):
    """Calling status through MCP gives the same counts as the operation."""
    proj = str(tmp_path / "proj")
    ops.init(proj)
    ops.add(proj, [str(FIX / f"{SAMPLES[0]}.csmp")])
    result = asyncio.run(build_server().call_tool("status", {"project": proj}))
    assert not result.is_error
    assert json.loads(result.content[0].text)["counts"] == ops.status(proj)["counts"]


def test_mcp_error_is_reported(tmp_path):
    """A RevoiceError becomes a tool error that keeps its message for the agent."""
    with pytest.raises(ToolError, match="project.yaml"):
        asyncio.run(build_server().call_tool("status", {"project": str(tmp_path)}))


def test_mcp_rejects_relative_paths():
    """Relative paths are refused: the server's working folder is not the user's."""
    with pytest.raises(ToolError, match="абсолютный"):
        asyncio.run(build_server().call_tool("status", {"project": "."}))


def test_mcp_unexpected_error_keeps_message(tmp_path, monkeypatch):
    """A non-RevoiceError failure still reaches the agent with its type and message."""
    def boom(project: str) -> dict:
        """Fail unexpectedly."""
        raise ValueError("сломалось")

    monkeypatch.setitem(ops.OPS, "status", boom)
    with pytest.raises(ToolError, match="сломалось"):
        asyncio.run(build_server().call_tool("status", {"project": str(tmp_path)}))


def test_mcp_instructions_describe_performed_markup():
    """The agent learns that markup is performed, how markup-only edits work, and the defaults."""
    from revoice.mcp_server import INSTRUCTIONS
    assert "perform" in INSTRUCTIONS and "For now voicing applies only" not in INSTRUCTIONS
    assert "markup-not-applied" in INSTRUCTIONS and "4 dB" in INSTRUCTIONS


def test_mcp_instructions_describe_recordings():
    """The agent learns the workflow for long recordings with background and several voices."""
    from revoice.mcp_server import INSTRUCTIONS
    assert "split" in INSTRUCTIONS and "group_name" in INSTRUCTIONS and "two-voices" in INSTRUCTIONS


def test_every_changing_tool_takes_the_lock():
    """Tools that change the project or the library run one at a time; only reading tools run alongside."""
    from revoice.mcp_server import READ_ONLY
    from revoice.ops import OPS
    assert READ_ONLY <= set(OPS)
    assert {"line_cut", "line_join", "line_bounds", "group_name", "text_set", "split", "voice"}.isdisjoint(READ_ONLY)
    assert READ_ONLY == {"status", "todo", "brief", "takes", "models_show", "models_check", "character_list",
                         "glossary_show", "doctor"}


def test_instructions_ask_before_downloading():
    """The agent is told to show the missing models and ask the person before models_download."""
    from revoice.mcp_server import INSTRUCTIONS
    assert "models_check" in INSTRUCTIONS and "models_download" in INSTRUCTIONS and "ask" in INSTRUCTIONS
