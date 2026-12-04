"""Rig tables for the tests. Every number is INVENTED; none describes an instrument."""

from __future__ import annotations

import copy
import json

import pytest

from tcat_design import rig

#: A box table: a pulsed mole fraction at a fixed total flow, a fixed temperature box.
BOX_DOCUMENT = {
    "name": "test-box",
    "_provenance": "INVENTED for this test suite; describes no instrument.",
    "bit_period_s": {"low": 1.0, "high": 8.0, "derivation": "invented"},
    "register_length": {"low": 4, "high": 6, "derivation": "invented"},
    "duration_s_max": {"value": 200.0, "derivation": "invented"},
    "temperature_K": {"low": 420.0, "high": 480.0, "derivation": "invented"},
    "base_conditions": {"pressure_kPa": 100.0, "total_flow_sccm": 50.0,
                        "feed_mol_frac": {"O2": 0.10}, "derivation": "invented"},
    "high_mol_frac": {"low": 0.01, "high": 0.03, "derivation": "invented"},
    "low_mol_frac": {"low": 0.0, "high": 0.002, "derivation": "invented"},
}


@pytest.fixture
def box_document():
    """The box table as a file would hold it, free to edit."""
    return copy.deepcopy(BOX_DOCUMENT)


@pytest.fixture
def generic_document():
    """The built-in table as a file would hold it, free to edit."""
    return copy.deepcopy(rig.GENERIC_EXAMPLE)


@pytest.fixture
def write_table(tmp_path):
    """Write a table to a JSON file under a fresh directory; return the path."""
    def write(document, name="rig-table.json", directory="a", **dumps):
        path = tmp_path / directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document, **dumps), encoding="utf-8")
        return path
    return write
