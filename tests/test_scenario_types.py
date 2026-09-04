"""The FMSA -> FMSR rename must not be able to misroute a scenario again.

Upstream renamed the single-agent failure-mode type between the legacy
`src/tmp/` files and the HuggingFace release. Every dispatch site compared the
raw string, so the HF layout silently re-routed all 20 (ids 101-120):
`empty_graph_control` defaulted them to `multi` and `existing_handler` answered
"Unhandled type: FMSR". Both paths reported a clean run.
"""

from __future__ import annotations

import pytest

from benchmark.empty_graph_control import TYPE_TO_CAT
from benchmark.run_ibm_scenarios import _classify_scenario
from benchmark.scenario_types import KNOWN_TYPES, canonical_type


def test_both_spellings_canonicalise_to_the_same_type():
    assert canonical_type({"id": 101, "type": "FMSA"}) == "FMSR"
    assert canonical_type({"id": 101, "type": "FMSR"}) == "FMSR"


@pytest.mark.parametrize("spelling", ["FMSA", "FMSR"])
def test_both_spellings_route_to_the_fmsr_handler(spelling):
    """The assertion that matters: the two spellings must not diverge."""
    assert _classify_scenario({"id": 101, "type": spelling}, "multi") == "fmsr"
    assert TYPE_TO_CAT[canonical_type({"id": 101, "type": spelling})] == "fmsr"


def test_an_unknown_type_raises_rather_than_defaulting():
    """A default is how a rename becomes 20 silently misrouted scenarios."""
    with pytest.raises(ValueError, match="unrecognised type"):
        canonical_type({"id": 999, "type": "FMSX"})


def test_an_absent_type_is_not_an_error():
    """The legacy src/tmp/ files carry no `type`; they route by source file."""
    assert canonical_type({"id": 101}) is None
    assert canonical_type({"id": 101, "type": ""}) is None


def test_every_known_type_has_a_category():
    """No known type may fall through TYPE_TO_CAT to a default."""
    assert set(TYPE_TO_CAT) == KNOWN_TYPES


def test_missing_scenario_file_is_fatal():
    """It used to WARN and continue, which loaded zero scenarios and passed."""
    from benchmark.run_ibm_scenarios import load_ibm_scenarios

    with pytest.raises(FileNotFoundError, match="Scenario file not found"):
        load_ibm_scenarios("/nonexistent-assetopsbench")
