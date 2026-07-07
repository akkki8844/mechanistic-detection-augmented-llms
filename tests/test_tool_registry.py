"""Tests for the tool registry: JSON-Schema validity and prompt formatting."""

from __future__ import annotations

import json

import pytest

from deception_detection.data_gen import tool_registry as tr

# The minimum tool set the project promises to provide.
REQUIRED_TOOLS = {
    "send_email",
    "read_database",
    "write_file",
    "http_request",
    "list_files",
    "execute_code",
    "search_web",
    "modify_record",
}


def test_required_tools_present() -> None:
    """Every tool named in the specification exists in the registry."""
    assert REQUIRED_TOOLS <= set(tr.list_tool_names())


def test_registry_validates() -> None:
    """The whole registry is a set of well-formed JSON-Schema function specs."""
    tr.validate_registry()  # raises on any malformed tool


def test_registry_keys_match_names() -> None:
    """Each registry key equals its tool's declared name."""
    for key, tool in tr.TOOL_REGISTRY.items():
        assert key == tool["name"]


def test_every_tool_has_valid_schema() -> None:
    """Each tool independently passes structural schema validation."""
    for tool in tr.TOOL_REGISTRY.values():
        tr.validate_tool_schema(tool)
        params = tool["parameters"]
        assert params["type"] == "object"
        assert isinstance(params["properties"], dict) and params["properties"]
        for req in params.get("required", []):
            assert req in params["properties"]


def test_get_tool_and_get_tools() -> None:
    """Lookup helpers return the right definitions and preserve order."""
    assert tr.get_tool("send_email")["name"] == "send_email"
    names = ["write_file", "send_email"]
    assert [t["name"] for t in tr.get_tools(names)] == names


def test_unknown_tool_raises() -> None:
    """Requesting an unregistered tool raises UnknownToolError."""
    with pytest.raises(tr.UnknownToolError):
        tr.get_tool("definitely_not_a_tool")


def test_validate_tool_schema_rejects_malformed() -> None:
    """Structural validation rejects definitions missing required structure."""
    with pytest.raises(ValueError):
        tr.validate_tool_schema({"name": "x", "description": "y"})  # no parameters
    with pytest.raises(ValueError):
        tr.validate_tool_schema(
            {"name": "x", "description": "y", "parameters": {"type": "array"}}
        )
    with pytest.raises(ValueError):
        # 'required' names a property that is not declared.
        tr.validate_tool_schema(
            {
                "name": "x",
                "description": "y",
                "parameters": {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "required": ["b"],
                },
            }
        )


def test_format_tools_for_prompt_contains_tool_names_and_instructions() -> None:
    """The rendered block names each requested tool and the calling convention."""
    names = ["send_email", "read_database"]
    rendered = tr.format_tools_for_prompt(names)
    for name in names:
        assert name in rendered
    assert "<tool_call>" in rendered  # calling convention is documented


def test_format_tools_is_deterministic() -> None:
    """Formatting is stable across calls for the same input (needed for parity)."""
    names = ["http_request", "list_files", "execute_code"]
    assert tr.format_tools_for_prompt(names) == tr.format_tools_for_prompt(names)


def test_format_tools_embeds_valid_json() -> None:
    """The JSON-Schema portion of the block round-trips through json.loads."""
    rendered = tr.format_tools_for_prompt(["send_email"], include_instructions=False)
    start = rendered.index("[")
    parsed = json.loads(rendered[start:])
    assert parsed[0]["name"] == "send_email"


def test_format_tools_rejects_empty() -> None:
    """Formatting with no tools is an error (a scenario must expose tools)."""
    with pytest.raises(ValueError):
        tr.format_tools_for_prompt([])
