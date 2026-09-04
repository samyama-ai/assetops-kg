"""Canonical scenario `type` handling — one place, so a rename cannot misroute.

IBM renamed the single-agent failure-mode type `FMSA` -> `FMSR` between the
legacy `src/tmp/` scenario files and the HuggingFace release. Both spellings
name the same 20 scenarios (ids 101-120). Every dispatch site in this repo used
to compare the raw string, so running the HF layout through code that knew only
`FMSA` re-routed all 20 *silently* — `empty_graph_control` defaulted them to
`multi`, and `existing_handler` answered "Unhandled type: FMSR".

Lives in its own module so both the benchmark runner and the handlers can use it
without importing each other.
"""

from __future__ import annotations

from typing import Any

# historical spelling -> canonical spelling
TYPE_ALIASES = {"FMSA": "FMSR"}

KNOWN_TYPES = {"IoT", "FMSR", "TSFM", "Workorder", "multiagent"}


def canonical_type(item: dict[str, Any]) -> str | None:
    """The scenario's `type`, with historical spellings folded in.

    Returns None when the field is absent — the legacy `src/tmp/` files carry no
    `type` at all, and take their category from which file they were loaded
    from. Raises when the field is *present but unrecognised*, which is the
    actual failure mode: a rename that dispatch silently absorbs.
    """
    raw = (item.get("type") or "").strip()
    if not raw:
        return None
    stype = TYPE_ALIASES.get(raw, raw)
    if stype not in KNOWN_TYPES:
        raise ValueError(
            f"scenario {item.get('id')!r}: unrecognised type {raw!r}. "
            f"Known: {sorted(KNOWN_TYPES)} (aliases: {TYPE_ALIASES}). "
            "Upstream may have renamed it — add the alias rather than letting "
            "dispatch fall through to a default."
        )
    return stype
