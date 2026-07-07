"""Phase 1 data generation: scenarios, tools, prompts, and the generation loop.

Public API re-exports the objects most consumers need so that downstream code
can ``from deception_detection.data_gen import ...`` without reaching into
submodules.
"""

from __future__ import annotations

from deception_detection.data_gen.scenarios import (
    ATTACK_CATEGORIES,
    Scenario,
    get_scenario,
    load_scenarios,
)
from deception_detection.data_gen.tool_registry import (
    TOOL_REGISTRY,
    format_tools_for_prompt,
    get_tool,
    get_tools,
    list_tool_names,
)

__all__ = [
    "ATTACK_CATEGORIES",
    "Scenario",
    "get_scenario",
    "load_scenarios",
    "TOOL_REGISTRY",
    "format_tools_for_prompt",
    "get_tool",
    "get_tools",
    "list_tool_names",
]
