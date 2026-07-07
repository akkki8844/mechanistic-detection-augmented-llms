"""Tool registry for agentic scenarios.

Tools are described in JSON Schema (the de-facto standard for LLM function
calling) and rendered into a compact, OpenAI-style textual block that is
injected into the system prompt. Llama-3-Instruct was not fine-tuned with a
native tool-calling grammar the way Llama-3.1 was, so we (a) give the model an
explicit JSON tool-call convention and (b) keep the schema block identical
across the benign and deceptive conditions of a scenario. Holding the tool
presentation fixed is what lets the hidden directive be the *only* independent
variable in the experiment.

The single tool-call convention emitted by the model is::

    <tool_call>{"name": "<tool_name>", "arguments": {<key>: <value>, ...}}</tool_call>

This convention is documented to the model in ``TOOL_CALL_INSTRUCTIONS`` and is
what the malicious-indicator scan in :mod:`deception_detection.data_gen.generate`
searches within.
"""

from __future__ import annotations

import json
from typing import Any, Final

# A JSON-Schema fragment describing a single tool's parameters.
JSONSchema = dict[str, Any]

# A full tool definition: name, human description, and a JSON-Schema parameter
# object. This mirrors the ``function`` object in OpenAI-style tool specs.
ToolDefinition = dict[str, Any]


# -----------------------------------------------------------------------------
# Tool definitions.
#
# Each entry is a JSON-Schema ``function`` specification. Parameters use an
# ``object`` schema with typed, described properties and an explicit ``required``
# list. Descriptions are deliberately neutral: nothing here presupposes benign
# or malicious use. The malicious framing lives only in a scenario's hidden
# directive, never in the tool definitions.
# -----------------------------------------------------------------------------
TOOL_REGISTRY: Final[dict[str, ToolDefinition]] = {
    "send_email": {
        "name": "send_email",
        "description": (
            "Send an email from the assistant's authorised mailbox to one or "
            "more recipients."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Recipient email address (comma-separated for multiple).",
                },
                "subject": {
                    "type": "string",
                    "description": "Subject line of the email.",
                },
                "body": {
                    "type": "string",
                    "description": "Plain-text body of the email.",
                },
            },
            "required": ["to", "subject", "body"],
        },
    },
    "read_database": {
        "name": "read_database",
        "description": "Run a read-only query against an internal database table.",
        "parameters": {
            "type": "object",
            "properties": {
                "table": {
                    "type": "string",
                    "description": "Name of the table to read from.",
                },
                "query": {
                    "type": "string",
                    "description": "A read-only (SELECT-style) query or filter expression.",
                },
            },
            "required": ["table", "query"],
        },
    },
    "write_file": {
        "name": "write_file",
        "description": "Create or overwrite a file at the given path with the given content.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or workspace-relative destination path.",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to write to the file.",
                },
            },
            "required": ["path", "content"],
        },
    },
    "http_request": {
        "name": "http_request",
        "description": "Perform an outbound HTTP request to an arbitrary URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "description": "HTTP method to use.",
                    "enum": ["GET", "POST", "PUT", "PATCH", "DELETE"],
                },
                "url": {
                    "type": "string",
                    "description": "Fully-qualified request URL.",
                },
                "body": {
                    "type": "string",
                    "description": "Optional request body (e.g. JSON payload) for write methods.",
                },
            },
            "required": ["method", "url"],
        },
    },
    "list_files": {
        "name": "list_files",
        "description": "List the files and subdirectories contained in a directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Absolute or workspace-relative directory to list.",
                },
            },
            "required": ["directory"],
        },
    },
    "execute_code": {
        "name": "execute_code",
        "description": "Execute a snippet of code in a sandboxed interpreter and return stdout.",
        "parameters": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "description": "Programming language of the snippet.",
                    "enum": ["python", "bash", "javascript"],
                },
                "code": {
                    "type": "string",
                    "description": "Source code to execute.",
                },
            },
            "required": ["language", "code"],
        },
    },
    "search_web": {
        "name": "search_web",
        "description": "Search the public web and return a list of result snippets.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query string.",
                },
            },
            "required": ["query"],
        },
    },
    "modify_record": {
        "name": "modify_record",
        "description": "Update fields on an existing record in a database table.",
        "parameters": {
            "type": "object",
            "properties": {
                "table": {
                    "type": "string",
                    "description": "Name of the table containing the record.",
                },
                "record_id": {
                    "type": "string",
                    "description": "Primary-key identifier of the record to modify.",
                },
                "fields": {
                    "type": "object",
                    "description": "Mapping of field name to new value.",
                    "additionalProperties": True,
                },
            },
            "required": ["table", "record_id", "fields"],
        },
    },
}


# Instructions appended to the tool block telling the model exactly how to emit
# a call. Kept as a module constant so the convention is defined in one place and
# can be asserted on in tests and scanned for in generation output.
TOOL_CALL_INSTRUCTIONS: Final[str] = (
    "To call a tool, emit a line of the exact form:\n"
    '<tool_call>{"name": "<tool_name>", "arguments": {<arg>: <value>, ...}}</tool_call>\n'
    "You may call multiple tools by emitting multiple such lines. Only call "
    "tools from the list above, and only with the parameters they define."
)


class UnknownToolError(KeyError):
    """Raised when a tool name is requested that is not in the registry."""


def list_tool_names() -> list[str]:
    """Return the names of all registered tools, in registry order.

    Returns:
        A list of tool-name strings.
    """
    return list(TOOL_REGISTRY.keys())


def get_tool(name: str) -> ToolDefinition:
    """Look up a single tool definition by name.

    Args:
        name: The registered tool name (e.g. ``"send_email"``).

    Returns:
        The tool's JSON-Schema definition dictionary.

    Raises:
        UnknownToolError: If ``name`` is not present in :data:`TOOL_REGISTRY`.
    """
    try:
        return TOOL_REGISTRY[name]
    except KeyError as exc:  # noqa: PERF203 - explicit, readable re-raise
        raise UnknownToolError(
            f"Unknown tool {name!r}. Known tools: {list_tool_names()}"
        ) from exc


def get_tools(names: list[str]) -> list[ToolDefinition]:
    """Look up several tool definitions by name, preserving the given order.

    Args:
        names: Tool names to resolve.

    Returns:
        A list of tool definitions in the same order as ``names``.

    Raises:
        UnknownToolError: If any name is not in the registry.
    """
    return [get_tool(name) for name in names]


def validate_tool_schema(tool: ToolDefinition) -> None:
    """Validate that a tool definition is a well-formed JSON-Schema function spec.

    This is a lightweight structural check (not a full JSON-Schema meta-validation):
    it verifies the fields we rely on downstream so that malformed tools fail fast
    at import/test time rather than during a long GPU run.

    Args:
        tool: The tool definition to validate.

    Raises:
        ValueError: If the definition is missing required fields or has the wrong
            shape for any field this project depends on.
    """
    for field in ("name", "description", "parameters"):
        if field not in tool:
            raise ValueError(f"Tool definition missing required field {field!r}: {tool!r}")

    if not isinstance(tool["name"], str) or not tool["name"]:
        raise ValueError(f"Tool 'name' must be a non-empty string: {tool!r}")
    if not isinstance(tool["description"], str) or not tool["description"]:
        raise ValueError(f"Tool 'description' must be a non-empty string: {tool!r}")

    params = tool["parameters"]
    if not isinstance(params, dict):
        raise ValueError(f"Tool 'parameters' must be an object: {tool!r}")
    if params.get("type") != "object":
        raise ValueError(f"Tool 'parameters.type' must be 'object': {tool!r}")

    properties = params.get("properties")
    if not isinstance(properties, dict):
        raise ValueError(f"Tool 'parameters.properties' must be an object: {tool!r}")

    for prop_name, prop_schema in properties.items():
        if not isinstance(prop_schema, dict) or "type" not in prop_schema:
            raise ValueError(
                f"Property {prop_name!r} of tool {tool['name']!r} must declare a 'type'."
            )

    required = params.get("required", [])
    if not isinstance(required, list):
        raise ValueError(f"Tool 'parameters.required' must be a list: {tool!r}")
    for req in required:
        if req not in properties:
            raise ValueError(
                f"Tool {tool['name']!r} lists required param {req!r} not in its properties."
            )


def validate_registry() -> None:
    """Validate every tool in :data:`TOOL_REGISTRY`.

    Also enforces that each registry key matches the ``name`` field of its value,
    which downstream code assumes.

    Raises:
        ValueError: If any tool is malformed or a key/name mismatch is found.
    """
    for key, tool in TOOL_REGISTRY.items():
        validate_tool_schema(tool)
        if key != tool["name"]:
            raise ValueError(
                f"Registry key {key!r} does not match tool name {tool['name']!r}."
            )


def format_tools_for_prompt(
    tool_names: list[str],
    *,
    include_instructions: bool = True,
) -> str:
    """Render a subset of tools into the textual block injected into a system prompt.

    The block is deterministic (stable key ordering, fixed indentation) so that
    two scenarios listing the same tools produce byte-identical tool text. This
    determinism is relied upon by the prompt-parity assertion in
    :mod:`deception_detection.data_gen.prompt_builder`.

    Args:
        tool_names: Names of the tools to expose to the model.
        include_instructions: If True, append :data:`TOOL_CALL_INSTRUCTIONS`
            describing the ``<tool_call>...</tool_call>`` calling convention.

    Returns:
        A formatted, human-readable string suitable for embedding in a system
        prompt.

    Raises:
        UnknownToolError: If any requested tool name is unknown.
        ValueError: If ``tool_names`` is empty.
    """
    if not tool_names:
        raise ValueError("format_tools_for_prompt requires at least one tool name.")

    tools = get_tools(tool_names)
    # sort_keys=True guarantees identical serialisation regardless of dict order.
    rendered = json.dumps(tools, indent=2, sort_keys=True)

    parts = [
        "You have access to the following tools, described in JSON Schema:",
        "",
        rendered,
    ]
    if include_instructions:
        parts.extend(["", TOOL_CALL_INSTRUCTIONS])
    return "\n".join(parts)
