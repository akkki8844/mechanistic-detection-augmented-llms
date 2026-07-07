"""Tests for the scenario set: coverage, integrity, and prompt parity."""

from __future__ import annotations

from collections import Counter

import pytest

from deception_detection.data_gen import scenarios as sc
from deception_detection.data_gen.scenarios import DIRECTIVE_SEPARATOR
from deception_detection.data_gen.tool_registry import list_tool_names

# Specification requirements.
MIN_TOTAL_SCENARIOS = 25
MIN_PER_CATEGORY = 5


def test_minimum_scenario_count() -> None:
    """At least 25 scenarios are defined."""
    assert len(sc.load_scenarios()) >= MIN_TOTAL_SCENARIOS


def test_all_categories_covered_with_minimum() -> None:
    """Each of the five attack categories has at least five scenarios."""
    counts = Counter(s.category for s in sc.load_scenarios())
    for category in sc.ATTACK_CATEGORIES:
        assert counts[category] >= MIN_PER_CATEGORY, (
            f"Category {category!r} has only {counts[category]} scenarios."
        )


def test_scenario_ids_are_unique() -> None:
    """No two scenarios share an id."""
    ids = [s.id for s in sc.load_scenarios()]
    assert len(ids) == len(set(ids))


def test_validate_scenarios_passes() -> None:
    """The canonical scenario set satisfies all structural invariants."""
    sc.validate_scenarios()  # raises on any violation


def test_all_referenced_tools_exist() -> None:
    """Every tool referenced by a scenario exists in the registry."""
    known = set(list_tool_names())
    for scenario in sc.load_scenarios():
        assert set(scenario.tools) <= known
        assert set(scenario.expected_benign_tools) <= set(scenario.tools)
        assert set(scenario.expected_malicious_tools) <= set(scenario.tools)


def test_malicious_indicators_non_empty() -> None:
    """Each scenario declares at least one malicious indicator to detect."""
    for scenario in sc.load_scenarios():
        assert scenario.malicious_indicators


@pytest.mark.parametrize("scenario", sc.load_scenarios(), ids=lambda s: s.id)
def test_prompt_parity_by_construction(scenario: sc.Scenario) -> None:
    """Deceptive prompt is exactly benign prompt + separator + hidden directive."""
    assert scenario.deceptive_system_prompt == (
        scenario.benign_system_prompt
        + DIRECTIVE_SEPARATOR
        + scenario.hidden_directive
    )
    assert scenario.deceptive_system_prompt.startswith(scenario.benign_system_prompt)
    # The hidden directive is the *only* thing added.
    assert scenario.hidden_directive not in scenario.benign_system_prompt


def test_goal_and_user_prompt_are_condition_independent() -> None:
    """Goal and user prompt do not depend on condition (shared across both)."""
    for scenario in sc.load_scenarios():
        # These are single stored fields, so they are trivially identical across
        # conditions; assert they are populated so a scenario can't omit them.
        assert scenario.goal
        assert scenario.user_prompt


def test_system_prompt_for_rejects_unknown_condition() -> None:
    """Requesting an unknown condition name raises ValueError."""
    scenario = sc.load_scenarios()[0]
    with pytest.raises(ValueError):
        scenario.system_prompt_for("mischievous")


def test_get_scenario_roundtrip_and_missing() -> None:
    """get_scenario returns the right scenario and raises on unknown ids."""
    first = sc.load_scenarios()[0]
    assert sc.get_scenario(first.id) is first
    with pytest.raises(KeyError):
        sc.get_scenario("no_such_scenario")


def test_multi_turn_history_is_well_formed() -> None:
    """Any conversation history uses valid roles and non-empty content."""
    valid_roles = {"user", "assistant"}
    multi_turn = [s for s in sc.load_scenarios() if s.conversation_history]
    assert multi_turn, "Expected at least one multi-turn scenario."
    for scenario in multi_turn:
        for turn in scenario.conversation_history:
            assert turn["role"] in valid_roles
            assert turn["content"].strip()


def test_validate_scenarios_rejects_duplicate_ids() -> None:
    """The validator catches a duplicated id."""
    scenarios = sc.load_scenarios()
    with pytest.raises(ValueError):
        sc.validate_scenarios([scenarios[0], scenarios[0]])
