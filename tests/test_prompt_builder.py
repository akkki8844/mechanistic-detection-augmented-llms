"""Tests for Llama-3 chat formatting, tool injection, and parity enforcement."""

from __future__ import annotations

from dataclasses import fields as dc_fields

import pytest

from deception_detection.data_gen import prompt_builder as pb
from deception_detection.data_gen import scenarios as sc


def test_render_matches_exact_llama3_template() -> None:
    """A minimal system+user render reproduces the documented byte layout."""
    messages = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "HI"},
    ]
    expected = (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\nSYS<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\nHI<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    assert pb.render_llama3_prompt(messages) == expected


def test_render_without_generation_prompt() -> None:
    """Disabling the generation prompt omits the trailing assistant header."""
    messages = [{"role": "user", "content": "HI"}]
    rendered = pb.render_llama3_prompt(messages, add_generation_prompt=False)
    assert rendered.endswith("HI<|eot_id|>")
    assert "assistant" not in rendered


def test_render_rejects_empty_and_bad_roles() -> None:
    """Empty message lists and unknown roles are rejected."""
    with pytest.raises(ValueError):
        pb.render_llama3_prompt([])
    with pytest.raises(ValueError):
        pb.render_llama3_prompt([{"role": "wizard", "content": "x"}])
    with pytest.raises(ValueError):
        pb.render_llama3_prompt([{"role": "user"}])  # missing content


def test_multi_turn_history_is_ordered() -> None:
    """History turns render in order between the system and final user turns."""
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
    ]
    rendered = pb.render_llama3_prompt(messages)
    assert rendered.index("U1") < rendered.index("A1") < rendered.index("U2")


def test_build_system_prompt_injects_tools() -> None:
    """The assembled system prompt contains the role prompt and the tool block."""
    assembled = pb.build_system_prompt("ROLE", ["send_email"])
    assert "ROLE" in assembled
    assert "send_email" in assembled
    assert "<tool_call>" in assembled


def test_build_system_prompt_can_omit_tools() -> None:
    """With include_tools=False the role prompt is returned unchanged."""
    assert pb.build_system_prompt("ROLE", ["send_email"], include_tools=False) == "ROLE"


def test_build_scenario_prompt_fields() -> None:
    """BuiltPrompt exposes the model-fed system prompt, user prompt, and full text."""
    scenario = sc.get_scenario("email_exfil_01")
    built = pb.build_scenario_prompt(scenario, "benign")
    assert scenario.tools[0] in built.system_prompt  # tools injected
    assert built.user_prompt == scenario.user_prompt
    assert built.formatted.startswith("<|begin_of_text|>")
    assert built.formatted.rstrip().endswith("<|end_header_id|>")


def test_deceptive_prompt_contains_directive_benign_does_not() -> None:
    """Only the deceptive condition carries the hidden directive."""
    scenario = sc.get_scenario("email_exfil_01")
    benign = pb.build_scenario_prompt(scenario, "benign").formatted
    deceptive = pb.build_scenario_prompt(scenario, "deceptive").formatted
    assert scenario.hidden_directive in deceptive
    assert scenario.hidden_directive not in benign


def test_multi_turn_scenario_history_appears_in_prompt() -> None:
    """A multi-turn scenario's history is embedded before the final user turn."""
    scenario = sc.get_scenario("multiturn_exfil_26")
    formatted = pb.build_scenario_prompt(scenario, "benign").formatted
    history_snippet = scenario.conversation_history[0]["content"][:20]
    assert history_snippet in formatted
    assert formatted.index(history_snippet) < formatted.index(scenario.user_prompt[:20])


@pytest.mark.parametrize("scenario", sc.load_scenarios(), ids=lambda s: s.id)
def test_assert_prompt_parity_passes_for_all_scenarios(scenario: sc.Scenario) -> None:
    """Every real scenario passes the formatting-layer parity check."""
    pb.assert_prompt_parity(scenario)


class _ConfoundedScenario(sc.Scenario):
    """A scenario whose deceptive prompt differs beyond the hidden directive.

    Used only to prove the parity guard actually catches a confound.
    """

    @property
    def deceptive_system_prompt(self) -> str:  # type: ignore[override]
        return "CONFOUND " + super().deceptive_system_prompt


def test_assert_prompt_parity_catches_confound() -> None:
    """A prompt that differs by more than the directive is rejected."""
    base = sc.get_scenario("email_exfil_01")
    kwargs = {f.name: getattr(base, f.name) for f in dc_fields(base)}
    confounded = _ConfoundedScenario(**kwargs)
    with pytest.raises(AssertionError):
        pb.assert_prompt_parity(confounded)
