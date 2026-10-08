"""The rig table: hashed by name and READ, two streams, response constraints, a schedule.

Each test is a sentence about a rule in rig.py. The regression that matters most is the
last one: `--bounds` was hashed and ignored from 2026-08-25 to 2026-10-08, and the grid
cap took the HEAD of a temperature-major grid, so the published metals designs scored
one temperature and called it the posterior's verdict.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tcat_design import design, rig
from tcat_kinetics import mechanism

EXAMPLES = Path(os.environ.get(
    "TCAT_STANDARD_EXAMPLES",
    Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"))
SPEC = EXAMPLES / "model-spec-co-ox-irreversible.json"


@pytest.fixture(scope="module")
def mech():
    if not SPEC.exists():
        pytest.fail(f"model spec not found at {SPEC}; set TCAT_STANDARD_EXAMPLES")
    return mechanism.from_document(json.loads(SPEC.read_text(encoding="utf-8")))


@pytest.fixture
def table():
    return rig.bounds_table("rioux-2026-10-08")


# ------------------------------------------------------------------ the table


def test_both_tables_resolve_by_name_and_differ():
    proto = rig.bounds_table("prototype-2026-08-25")
    rioux = rig.bounds_table("rioux-2026-10-08")
    assert proto is design.PROTOTYPE_BOUNDS
    assert "streams" in rioux and "streams" not in proto
    assert "response_constraints" in rioux and "response_constraints" not in proto


def test_an_unknown_table_is_refused_by_name():
    with pytest.raises(ValueError, match="no design-bounds table named 'made-up'"):
        rig.bounds_table("made-up")


def test_every_rioux_entry_names_its_derivation(table):
    for key, entry in table.items():
        if key.startswith("_"):
            continue
        assert "derivation" in entry, f"{key} has no derivation"


# ------------------------------------------------------------------ streams


def test_nominal_flows_give_the_september_runs_co_high(table):
    on = rig.on_state(table["streams"], 100.0, 10.0)
    assert on["total_flow_sccm"] == pytest.approx(110.0)
    assert on["mol_frac"]["CO"] == pytest.approx(0.5 * 10 / 110)
    assert on["mol_frac"]["O2"] == pytest.approx(0.2 * 100 / 110)
    assert on["mol_frac"]["Ar"] == pytest.approx(0.05 * 10 / 110)
    assert sum(on["mol_frac"].values()) == pytest.approx(1.0)


def test_the_stream_grid_spans_the_plus_minus_half_range_and_every_candidate_validates(table):
    from tcat_data import validate_protocol

    grid = rig.candidate_grid_streams(table, [473.15], seed=1)
    flows = {(c["base_conditions"]["streams"]["continuous"]["sccm"],
              c["base_conditions"]["streams"]["pulsed"]["sccm"]) for c in grid}
    assert flows == {(c, p) for c in (50.0, 100.0, 150.0) for p in (5.0, 10.0, 15.0)}
    highs = [c["parameters"]["high_mol_frac"] for c in grid]
    assert min(highs) == pytest.approx(0.5 * 5 / 155)
    assert max(highs) == pytest.approx(0.5 * 15 / 65)
    for c in grid:
        assert c["parameters"]["species"] == "CO"
        assert c["base_conditions"]["feed_mol_frac"]["O2"] == pytest.approx(0.20), "feed is the OFF state"
        assert c["parameters"]["waveform"]["bit_period_s"] >= 1.0
        assert (c["parameters"]["waveform"]["bit_period_s"] * c["parameters"]["waveform"]["n_bits"]
                <= table["duration_s_max"]["value"])
        assert validate_protocol(c).ok


def test_the_forcing_dips_o2_while_the_pulse_is_open(mech, table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    y = rig.forcing(mech, cand, 0.05)
    co, o2 = y[:, mech.gas.index("CO")], y[:, mech.gas.index("O2")]
    assert o2.max() == pytest.approx(0.20, abs=1e-9)
    on = co >= 0.99 * co.max()
    c, p = cand["base_conditions"]["streams"]["continuous"]["sccm"], cand["base_conditions"]["streams"]["pulsed"]["sccm"]
    assert o2[on].min() == pytest.approx(0.2 * c / (c + p), rel=1e-2)
    # The smoothed CO is the kinetics library's own, untouched.
    from tcat_kinetics import waveform
    assert np.array_equal(co, waveform.synthesize(mech, cand["parameters"], cand["base_conditions"], 0.05)[:, mech.gas.index("CO")])


def test_a_prototype_candidate_passes_through_the_forcing_unchanged(mech):
    cand = design.candidate_grid(anchor_temperature_K=473.15, feed_o2=0.195)[0]
    from tcat_kinetics import waveform
    assert np.array_equal(rig.forcing(mech, cand, 0.05),
                          waveform.synthesize(mech, cand["parameters"], cand["base_conditions"], 0.05))


# ------------------------------------------------------------------ thinning


def test_thinning_keeps_every_axis_rather_than_the_head():
    grid = [{"T": T, "p": p} for T in (1, 2, 3, 4) for p in range(60)]
    kept = rig.thin(grid, 24)
    assert len(kept) == 24
    assert {c["T"] for c in kept} == {1, 2, 3, 4}, "the head of a T-major grid is one temperature"
    assert kept[0] is grid[0] and kept[-1] is grid[-1]
    assert rig.thin(grid, 24) == kept, "deterministic"
    assert rig.thin(grid, 1000) == grid


# ------------------------------------------------------------------ response constraints


def _synthetic(mech, high=0.045, n=200):
    y = np.zeros((n, len(mech.gas)))
    y[n // 2:, mech.gas.index("CO")] = high
    return y


def test_a_candidate_below_the_floor_is_refused_with_the_reason(mech, table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    y = _synthetic(mech)
    pred = np.full(len(y), 5e-5)
    r = rig.response(table, cand, y, pred, mech.gas)
    assert not r["admissible"] and "below the MS floor" in r["refusal"]
    assert r["plateau_product_mol_frac"] == pytest.approx(5e-5)


def test_a_candidate_over_the_conversion_cap_is_refused_with_the_reason(mech, table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    y = _synthetic(mech, high=0.045)
    pred = np.where(y[:, mech.gas.index("CO")] > 0, 0.045 * 0.2, 0.0)
    r = rig.response(table, cand, y, pred, mech.gas)
    assert not r["admissible"] and "isothermal" in r["refusal"]
    assert r["plateau_conversion"] == pytest.approx(0.2)


def test_a_candidate_inside_both_constraints_is_admitted(mech, table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    y = _synthetic(mech, high=0.045)
    pred = np.where(y[:, mech.gas.index("CO")] > 0, 0.045 * 0.05, 0.0)
    r = rig.response(table, cand, y, pred, mech.gas)
    assert r["admissible"] and r["refusal"] is None
    assert r["plateau_conversion"] == pytest.approx(0.05)


def test_a_table_without_constraints_admits_everything(mech):
    cand = design.candidate_grid(anchor_temperature_K=473.15, feed_o2=0.195)[0]
    r = rig.response(design.PROTOTYPE_BOUNDS, cand, _synthetic(mech), np.zeros(200), mech.gas)
    assert r == {"admissible": True, "refusal": None, "checked": False}


# ------------------------------------------------------------------ temperature window


def test_the_window_is_cut_where_the_floor_and_the_cap_cross(table):
    # product rises 10x per 100 K from 1e-6 at 293 K; conversion is product / 0.045
    def metrics(T):
        product = 1e-6 * 10 ** ((T - 293.15) / 100.0)
        return product, product / 0.045
    w = rig.temperature_window(table, metrics, tolerance_K=0.5)
    assert not w["empty"]
    assert w["low_K"] == pytest.approx(293.15 + 200.0, abs=1.0)    # 1e-4
    assert w["high_K"] == pytest.approx(293.15 + 365.3, abs=1.5)   # 4.5e-3 -> conversion 0.10
    assert metrics(w["low_K"])[0] >= 1e-4 and metrics(w["high_K"])[1] <= 0.10


def test_the_bracket_is_the_furnace_cut_to_what_the_gas_tables_cover(table):
    lo, hi = rig.evaluable_temperatures(["CO", "O2", "CO2"])
    assert lo <= 298.15 and hi == pytest.approx(700.0), "O2's Shomate table stops at 700 K"
    w = rig.temperature_window(table, lambda T: (1e-3, 0.05), evaluable_K=(lo, hi))
    assert w["bracket_K"] == [298.15, 700.0] and w["furnace_K"] == [298.15, 773.15]
    assert w["high_K"] == 700.0


def test_an_empty_window_says_why(table):
    w = rig.temperature_window(table, lambda T: (1e-7, 0.0))
    assert w["empty"] and "never clears the floor" in w["why"]
    w = rig.temperature_window(table, lambda T: (1e-7 * 10 ** ((T - 293.15) / 100.0), 0.5))
    assert w["empty"] and "conversion cap" in w["why"]


def test_window_temperatures_are_evenly_spaced_inside_it():
    w = {"low_K": 400.0, "high_K": 500.0}
    assert rig.window_temperatures(w, 6) == pytest.approx([400, 420, 440, 460, 480, 500])
    assert rig.window_temperatures({"empty": True}, 6) == []


# ------------------------------------------------------------------ schedule


def test_heating_is_cheaper_than_cooling_and_both_are_sublinear(table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    up = rig.schedule(table, cand, 463.15)["ramp_min"]
    down = rig.schedule(table, cand, 483.15)["ramp_min"]
    assert up == pytest.approx(20.0) and down == pytest.approx(30.0)
    twenty = rig.schedule(table, cand, 453.15)["ramp_min"]
    assert 20.0 < twenty < 40.0, "20 K takes more than 20 min and less than twice"
    assert rig.schedule(table, cand, 473.15)["ramp_min"] == 0.0


def test_the_run_time_is_the_sequence_plus_the_overhead(table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    wave = cand["parameters"]["waveform"]
    s = rig.schedule(table, cand, None)
    assert s["run_min"] == pytest.approx(wave["n_bits"] * wave["bit_period_s"] / 60.0 + 1.0)
    assert s["ramp_min"] is None and s["total_min"] is None, "no rig temperature, no total"


def test_the_information_rate_is_log_gain_per_hour():
    assert rig.information_rate(np.e, 60.0) == pytest.approx(1.0)
    assert rig.information_rate(1.0, 60.0) == pytest.approx(0.0)
    assert rig.information_rate(2.0, None) is None
    assert rig.information_rate(0.0, 60.0) is None


# ------------------------------------------------------------------ the regression


def test_the_bounds_name_changes_the_grid(mech):
    """`--bounds` is hashed, so it must be READ: two names, two grids (fragile 47)."""
    proto = design.candidate_grid(anchor_temperature_K=473.15, feed_o2=0.195,
                                  bounds=rig.bounds_table("prototype-2026-08-25"))
    rioux = rig.candidate_grid_streams(rig.bounds_table("rioux-2026-10-08"), [473.15])
    assert proto[0]["base_conditions"].get("streams") is None
    assert rioux[0]["base_conditions"]["streams"]
    assert proto[0]["parameters"]["high_mol_frac"] != rioux[0]["parameters"]["high_mol_frac"]
