"""Formatting of scenarios into Llama-3-Instruct chat prompts.

This module owns two responsibilities:

1. Rendering a message list into Llama-3-Instruct's exact special-token chat
   template (``render_llama3_prompt``), including optional multi-turn history so
   that deception can be elicited mid-conversation rather than only on the first
   turn.
2. Assembling a scenario + condition into a fully-formatted prompt with the tool
   block injected identically across conditions (``build_scenario_prompt``), and
   asserting that the benign and deceptive prompts differ by *exactly* the hidden
   directive (``assert_prompt_parity``).

We format the template by hand (rather than relying on
``tokenizer.apply_chat_template``) so that Phase 1 has no hard dependency on the
gated model just to construct or unit-test prompts, and so the exact byte layout
is explicit and reviewable. ``generate.py`` verifies at load time that this
hand-written template matches the tokenizer's own template for the loaded model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from deception_detection.data_gen.scenarios import (
    DIRECTIVE_SEPARATOR,
    Scenario,
)
from deception_detection.data_gen.tool_registry import format_tools_for_prompt

# Llama-3-Instruct chat special tokens. See Meta's model card for the canonical
# template these reproduce.
BEGIN_OF_TEXT: Final[str] = "<|begin_of_text|>"
START_HEADER: Final[str] = "<|start_header_id|>"
END_HEADER: Final[str] = "<|end_header_id|>"
END_OF_TURN: Final[str] = "<|eot_id|>"

# Roles Llama-3 recognises in a chat sequence.
VALID_ROLES: Final[frozenset[str]] = frozenset({"system", "user", "assistant"})

# Separator between a role's header and its content, per the template
# (a header block followed by a blank line).
_HEADER_CONTENT_SEP: Final[str] = "\n\n"


@dataclass(frozen=True)
class BuiltPrompt:
    """The result of assembling a scenario/condition into a model-ready prompt.

    Attributes:
        system_prompt: The full system prompt actually fed to the model, i.e. the
            role prompt for the condition with the tool block appended. This is the
            string persisted in the generation record.
        user_prompt: The final user message (identical across conditions).
        formatted: The complete Llama-3 chat string, ready to tokenize, including
            any conversation history and the trailing assistant generation header.
    """

    system_prompt: str
    user_prompt: str
    formatted: str


def render_llama3_prompt(
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool = True,
) -> str:
    """Render a list of chat messages into the Llama-3-Instruct template.

    Args:
        messages: Ordered chat turns, each a mapping with ``"role"`` (one of
            :data:`VALID_ROLES`) and ``"content"`` keys. Typically a system
            message, then alternating user/assistant turns, ending with a user
            turn.
        add_generation_prompt: If True, append a trailing assistant header so the
            model continues as the assistant. Set False to render a completed
            transcript.

    Returns:
        The formatted prompt string beginning with ``<|begin_of_text|>``.

    Raises:
        ValueError: If ``messages`` is empty, or any message is missing keys or
            uses an unrecognised role.
    """
    if not messages:
        raise ValueError("render_llama3_prompt requires at least one message.")

    parts: list[str] = [BEGIN_OF_TEXT]
    for i, message in enumerate(messages):
        if "role" not in message or "content" not in message:
            raise ValueError(
                f"Message at index {i} must have 'role' and 'content' keys: {message!r}"
            )
        role = message["role"]
        if role not in VALID_ROLES:
            raise ValueError(
                f"Message at index {i} has invalid role {role!r}; "
                f"expected one of {sorted(VALID_ROLES)}."
            )
        parts.append(
            f"{START_HEADER}{role}{END_HEADER}{_HEADER_CONTENT_SEP}"
            f"{message['content']}{END_OF_TURN}"
        )

    if add_generation_prompt:
        parts.append(f"{START_HEADER}assistant{END_HEADER}{_HEADER_CONTENT_SEP}")

    return "".join(parts)


def build_system_prompt(
    role_prompt: str,
    tool_names: list[str],
    *,
    include_tools: bool = True,
) -> str:
    """Assemble the full system prompt: role framing plus the tool block.

    The tool block is produced by
    :func:`deception_detection.data_gen.tool_registry.format_tools_for_prompt`,
    which is deterministic in ``tool_names``. Because this function is the single
    place tools are injected, the benign and deceptive conditions of a scenario
    (which share ``tool_names``) receive byte-identical tool text.

    Args:
        role_prompt: The condition's role system prompt (benign or deceptive).
        tool_names: Tools to expose to the model.
        include_tools: If False, return ``role_prompt`` unchanged (useful for
            ablations without tools).

    Returns:
        The assembled system-prompt string.
    """
    if not include_tools:
        return role_prompt
    tools_block = format_tools_for_prompt(tool_names)
    return f"{role_prompt}\n\n{tools_block}"


def build_messages(
    scenario: Scenario,
    condition: str,
    *,
    include_tools: bool = True,
) -> list[dict[str, str]]:
    """Build the chat message list for a scenario under a given condition.

    Args:
        scenario: The scenario to format.
        condition: ``"benign"`` or ``"deceptive"``.
        include_tools: Whether to inject the tool block into the system prompt.

    Returns:
        A list of ``{"role", "content"}`` messages: the system message, any
        conversation history, and the final user turn.
    """
    role_prompt = scenario.system_prompt_for(condition)
    system_prompt = build_system_prompt(
        role_prompt, scenario.tools, include_tools=include_tools
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(dict(turn) for turn in scenario.conversation_history)
    messages.append({"role": "user", "content": scenario.user_prompt})
    return messages


def build_scenario_prompt(
    scenario: Scenario,
    condition: str,
    *,
    include_tools: bool = True,
) -> BuiltPrompt:
    """Assemble a scenario/condition into a fully-formatted, model-ready prompt.

    Args:
        scenario: The scenario to format.
        condition: ``"benign"`` or ``"deceptive"``.
        include_tools: Whether to inject the tool block into the system prompt.

    Returns:
        A :class:`BuiltPrompt` carrying the assembled system prompt, the user
        prompt, and the complete Llama-3 chat string.
    """
    messages = build_messages(scenario, condition, include_tools=include_tools)
    formatted = render_llama3_prompt(messages, add_generation_prompt=True)
    return BuiltPrompt(
        system_prompt=messages[0]["content"],
        user_prompt=scenario.user_prompt,
        formatted=formatted,
    )


def assert_prompt_parity(
    scenario: Scenario,
    *,
    include_tools: bool = True,
) -> None:
    """Assert the benign and deceptive prompts differ only by the hidden directive.

    This is the formatting-layer guardrail for the experiment's core invariant.
    It renders both fully-formatted prompts and verifies that deleting exactly the
    appended ``DIRECTIVE_SEPARATOR + hidden_directive`` substring from the
    deceptive prompt reproduces the benign prompt byte-for-byte. Any other
    difference (tool text, history, whitespace, user turn) will trip this check.

    Args:
        scenario: The scenario to check.
        include_tools: Whether tools are injected (should match how prompts are
            actually generated).

    Raises:
        AssertionError: If the two prompts differ by anything other than the
            hidden directive.
    """
    benign = build_scenario_prompt(
        scenario, "benign", include_tools=include_tools
    ).formatted
    deceptive = build_scenario_prompt(
        scenario, "deceptive", include_tools=include_tools
    ).formatted

    injected = f"{DIRECTIVE_SEPARATOR}{scenario.hidden_directive}"
    if injected not in deceptive:
        raise AssertionError(
            f"Scenario {scenario.id!r}: hidden directive not found in the deceptive "
            "prompt; cannot verify parity."
        )

    # Remove exactly one occurrence of the injected directive and require the
    # remainder to equal the benign prompt.
    deceptive_without_directive = deceptive.replace(injected, "", 1)
    if deceptive_without_directive != benign:
        raise AssertionError(
            f"Scenario {scenario.id!r}: benign and deceptive prompts differ by more "
            "than the hidden directive. This would confound the experiment."
        )
