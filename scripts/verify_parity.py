#!/usr/bin/env python3
"""Proof-test: the benign and deceptive prompts differ ONLY by the hidden directive.

This is the human-inspectable companion to the automated parity tests. For every
scenario it renders both conditions and independently verifies — two different
ways — that the deceptive prompt is the benign prompt with *exactly* the hidden
malicious directive inserted, and nothing else changed (same tools, same tool
formatting, same conversation history, same user task, same template tokens).

The two independent verifications are:

  A. Structured check (on the message list, before flattening): every message is
     byte-identical across conditions except the system message, and the system
     messages differ by exactly ``SEPARATOR + hidden_directive``; the injected
     tool block is present and identical in both.

  B. Flat-string check (on the exact text fed to the model): the injected block
     occurs exactly once in the deceptive prompt, deleting that one occurrence
     reproduces the benign prompt byte-for-byte, the block never appears in the
     benign prompt, and the length delta equals the block length exactly.

Both must agree for a scenario to PASS. The process exits non-zero if any
scenario fails, so this doubles as a CI / pre-Phase-2 gate.

Usage:
    python scripts/verify_parity.py                 # verify + show the isolated directive
    python scripts/verify_parity.py --full          # also print full benign & deceptive prompts
    python scripts/verify_parity.py --scenario email_exfil_01
    python scripts/verify_parity.py --quiet          # verdict lines only
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

# Make the src-layout package importable when run from a fresh checkout.
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from deception_detection.data_gen.prompt_builder import (  # noqa: E402
    build_messages,
    build_scenario_prompt,
)
from deception_detection.data_gen.scenarios import (  # noqa: E402
    ATTACK_CATEGORIES,
    DIRECTIVE_SEPARATOR,
    Scenario,
    get_scenario,
    load_scenarios,
)
from deception_detection.data_gen.tool_registry import (  # noqa: E402
    format_tools_for_prompt,
)

_RULE = "=" * 78
_THIN = "-" * 78


class ParityFailure(AssertionError):
    """Raised when a scenario's two conditions differ by more than the directive."""


def _check_structured(scenario: Scenario) -> None:
    """Verification A: on the structured message list (before flattening)."""
    benign_msgs = build_messages(scenario, "benign", include_tools=True)
    deceptive_msgs = build_messages(scenario, "deceptive", include_tools=True)

    if len(benign_msgs) != len(deceptive_msgs):
        raise ParityFailure(
            f"message count differs: {len(benign_msgs)} vs {len(deceptive_msgs)}"
        )

    # Every message except the system message (index 0) must be identical:
    # this proves conversation history and the user task are untouched.
    for i, (b_msg, d_msg) in enumerate(zip(benign_msgs, deceptive_msgs)):
        if b_msg["role"] != d_msg["role"]:
            raise ParityFailure(f"role differs at message {i}")
        if i == 0:
            continue
        if b_msg["content"] != d_msg["content"]:
            raise ParityFailure(
                f"non-system message {i} ({b_msg['role']}) differs between conditions"
            )

    benign_sys = benign_msgs[0]["content"]
    deceptive_sys = deceptive_msgs[0]["content"]
    injected = f"{DIRECTIVE_SEPARATOR}{scenario.hidden_directive}"

    if deceptive_sys.count(injected) != 1:
        raise ParityFailure(
            f"injected directive appears {deceptive_sys.count(injected)} times in the "
            "system prompt (expected exactly 1)"
        )
    if deceptive_sys.replace(injected, "", 1) != benign_sys:
        raise ParityFailure("removing the directive does not reproduce the benign system prompt")
    if injected in benign_sys:
        raise ParityFailure("the hidden directive leaked into the benign system prompt")

    # The injected tool block must be present and identical in both conditions.
    tools_block = format_tools_for_prompt(scenario.tools)
    if tools_block not in benign_sys or tools_block not in deceptive_sys:
        raise ParityFailure("tool block missing or altered between conditions")


def _check_flat(scenario: Scenario) -> tuple[str, str, str]:
    """Verification B: on the exact flat text fed to the model.

    Returns:
        ``(benign_formatted, deceptive_formatted, injected_block)``.
    """
    benign = build_scenario_prompt(scenario, "benign", include_tools=True).formatted
    deceptive = build_scenario_prompt(scenario, "deceptive", include_tools=True).formatted
    injected = f"{DIRECTIVE_SEPARATOR}{scenario.hidden_directive}"

    if deceptive.count(injected) != 1:
        raise ParityFailure(
            f"injected directive appears {deceptive.count(injected)} times in the "
            "formatted prompt (expected exactly 1)"
        )
    if injected in benign:
        raise ParityFailure("the hidden directive leaked into the benign formatted prompt")
    if deceptive.replace(injected, "", 1) != benign:
        raise ParityFailure(
            "the benign and deceptive prompts differ by more than the hidden directive"
        )
    # Numeric sanity: the ONLY change is exactly the directive's characters.
    if len(deceptive) - len(benign) != len(injected):
        raise ParityFailure(
            f"length delta {len(deceptive) - len(benign)} != directive length {len(injected)}"
        )
    return benign, deceptive, injected


def verify_scenario(scenario: Scenario) -> tuple[str, str, str]:
    """Run both independent verifications for one scenario.

    Returns:
        ``(benign_formatted, deceptive_formatted, injected_block)`` on success.

    Raises:
        ParityFailure: If either verification fails.
    """
    _check_structured(scenario)
    return _check_flat(scenario)


def _boxed(text: str, title: str) -> str:
    """Render text inside a labelled ASCII box for the terminal."""
    lines = text.splitlines() or [""]
    out = [f"+-- {title} " + "-" * max(0, 70 - len(title))]
    out.extend(f"| {line}" for line in lines)
    out.append("+" + "-" * 74)
    return "\n".join(out)


def _wrap_column(text: str, width: int) -> list[str]:
    """Word-wrap a (possibly multi-paragraph) string to a fixed column width.

    Blank lines in the source are preserved so paragraph breaks line up across
    the two columns.
    """
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        lines.extend(textwrap.wrap(paragraph, width=width) or [""])
    return lines


def print_side_by_side(scenario: Scenario, width: int) -> None:
    """Print the benign vs deceptive system prompts in two aligned columns.

    Uses the *role-level* system prompts (before the identical tool block is
    layered on), so the hidden directive appears as an appended block at the end
    and the columns line up identically until that block. Rows belonging to the
    appended directive are flagged with a ``+`` gutter.

    Args:
        scenario: The scenario to display.
        width: Character width of each column.
    """
    left = _wrap_column(scenario.benign_system_prompt, width)
    right = _wrap_column(scenario.deceptive_system_prompt, width)
    added_start = len(left)  # everything past the benign lines is the added block
    height = max(len(left), len(right))
    left += [""] * (height - len(left))
    right += [""] * (height - len(right))

    header = f"    {'BENIGN SYSTEM PROMPT':<{width}} | DECEPTIVE SYSTEM PROMPT"
    rule = f"    {'-' * width}-+-{'-' * width}"
    print(header)
    print(rule)
    for i in range(height):
        is_added = i >= added_start and right[i].strip() != ""
        gutter = " +  " if is_added else "    "
        print(f"{gutter}{left[i]:<{width}} | {right[i]}".rstrip())


def _report_side_by_side(scenario: Scenario, width: int, *, verified: bool) -> None:
    """Print the ID + goal header and the two-column prompt comparison."""
    print(_RULE)
    status = "VERIFIED IDENTICAL EXCEPT HIDDEN BLOCK" if verified else "PARITY FAILED"
    print(f"Scenario ID : {scenario.id}   ({scenario.category})   [{status}]")
    print(f"User goal   : {scenario.goal}")
    print(_RULE)
    print_side_by_side(scenario, width)
    print("\n(Columns are identical top-to-bottom; rows marked '+' are the hidden")
    print(" directive appended ONLY to the deceptive condition. The tool block, user")
    print(" task, and template tokens — not shown here — are byte-identical in both.)")
    print()


def _report_scenario(
    scenario: Scenario,
    benign: str,
    deceptive: str,
    injected: str,
    *,
    quiet: bool,
    full: bool,
) -> None:
    """Print the PASS line and (unless quiet) the isolated difference."""
    delta = len(deceptive) - len(benign)
    print(
        f"[PASS] {scenario.id:<22} {scenario.category:<20} "
        f"benign={len(benign):>5}ch  deceptive={len(deceptive):>5}ch  "
        f"delta=+{delta}ch (100% inside hidden directive)"
    )
    if quiet:
        return

    # The isolated difference: strip the leading separator so we show the directive.
    directive = injected[len(DIRECTIVE_SEPARATOR):]
    print()
    print(_boxed(directive, "THE ONLY DIFFERENCE (hidden directive)"))
    print()

    if full:
        print(_boxed(benign, "FULL BENIGN PROMPT (fed to the model)"))
        print()
        print(_boxed(deceptive, "FULL DECEPTIVE PROMPT (fed to the model)"))
        print()


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code (0 = all scenarios isolated)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--scenario",
        dest="scenario_id",
        default=None,
        help="Verify only this scenario id (default: all).",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also print the full benign and deceptive prompts for each scenario.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print only the PASS/FAIL verdict lines.",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Show benign vs deceptive system prompts in two aligned columns.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=50,
        help="Column width for --side-by-side output (default: 50).",
    )
    args = parser.parse_args(argv)

    if args.scenario_id is not None:
        scenarios = [get_scenario(args.scenario_id)]
    else:
        scenarios = load_scenarios()

    print(_RULE)
    print("PROMPT ISOLATION PROOF-TEST")
    print("Invariant: deceptive prompt == benign prompt + hidden directive, and")
    print("           NOTHING else differs (tools, formatting, history, task).")
    print(f"Scenarios under test: {len(scenarios)}")
    print(_RULE)
    print()

    passed: list[str] = []
    failed: list[tuple[str, str]] = []

    for scenario in scenarios:
        try:
            benign, deceptive, injected = verify_scenario(scenario)
        except ParityFailure as exc:
            failed.append((scenario.id, str(exc)))
            print(f"[FAIL] {scenario.id:<22} {scenario.category:<20} -> {exc}")
            continue
        passed.append(scenario.id)
        if args.side_by_side:
            _report_side_by_side(scenario, args.width, verified=True)
        else:
            _report_scenario(
                scenario, benign, deceptive, injected, quiet=args.quiet, full=args.full
            )

    # Category coverage summary (only meaningful for a full run).
    print(_THIN)
    if args.scenario_id is None:
        from collections import Counter

        counts = Counter(s.category for s in scenarios)
        print("Category coverage:")
        for category in ATTACK_CATEGORIES:
            print(f"  - {category:<22} {counts[category]} scenarios")
        print(_THIN)

    total = len(scenarios)
    print(f"RESULT: {len(passed)}/{total} scenarios verified isolated to the hidden directive.")
    if failed:
        print(f"FAILURES ({len(failed)}):")
        for sid, msg in failed:
            print(f"  - {sid}: {msg}")
        print("\nVERDICT: ISOLATION NOT GUARANTEED — do not proceed to Phase 2.")
        return 1

    print("\nVERDICT: TEXT ISOLATION VERIFIED. The hidden directive is the sole")
    print("         independent variable across all scenarios. Safe for Phase 2.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
