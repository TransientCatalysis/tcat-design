"""The rig table READ: two streams, response constraints, a schedule, a box.

Each test is a sentence about a rule in rig.py, run on the built-in generic table
(`generic-example`, every number invented) and on a box table read from a file.
The regression that matters most is the last section: a table is hashed, so every
entry of it must change what is enumerated, and the grid cap must not take the HEAD
of a temperature-major grid, which once scored one temperature and called it the
posterior's verdict.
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
    """The built-in streams table."""
    return rig.load_table("generic-example")


@pytest.fixture
def box(box_document, write_table):
    """A box table, loaded from a file as a campaign's would be."""
    return rig.load_table(str(write_table(box_document)))


# ------------------------------------------------------------------ the table


def test_the_two_shapes_load_and_differ(table, box):
    assert "streams" in table and "streams" not in box
    assert "response_constraints" in table and "response_constraints" not in box
    assert "high_mol_frac" in box and "high_mol_frac" not in table


def test_every_entry_of_the_generic_table_names_its_derivation(table):
    for key, entry in table.items():
        if key in ("name", "_provenance"):
            continue
        assert "derivation" in entry, f"{key} has no derivation"


# ------------------------------------------------------------------ streams


def test_nominal_flows_give_the_on_state_the_two_cylinders_imply(table):
    streams = table["streams"]
    c, p = streams["continuous"]["nominal_sccm"], streams["pulsed"]["nominal_sccm"]
    on = rig.on_state(streams, c, p)
    assert on["total_flow_sccm"] == pytest.approx(c + p)
    assert on["mol_frac"]["CO"] == pytest.approx(0.20 * p / (c + p))
    assert on["mol_frac"]["O2"] == pytest.approx(0.10 * c / (c + p))
    assert on["mol_frac"]["Ar"] == pytest.approx(0.02 * p / (c + p))
    assert sum(on["mol_frac"].values()) == pytest.approx(1.0)


def test_the_stream_grid_spans_the_tables_flows_and_every_candidate_validates(table):
    from tcat_data import validate_protocol

    grid = rig.candidate_grid_streams(table, [473.15], seed=1)
    flows = {(c["base_conditions"]["streams"]["continuous"]["sccm"],
              c["base_conditions"]["streams"]["pulsed"]["sccm"]) for c in grid}
    assert flows == {(c, p) for c in (60.0, 80.0, 100.0) for p in (10.0, 20.0, 30.0)}
    highs = [c["parameters"]["high_mol_frac"] for c in grid]
    assert min(highs) == pytest.approx(0.20 * 10 / 110)
    assert max(highs) == pytest.approx(0.20 * 30 / 90)
    for c in grid:
        assert c["parameters"]["species"] == "CO"
        assert c["base_conditions"]["feed_mol_frac"]["O2"] == pytest.approx(0.10), "feed is the OFF state"
        assert c["base_conditions"]["pressure_kPa"] == table["base_conditions"]["pressure_kPa"]
        assert c["parameters"]["waveform"]["bit_period_s"] >= table["bit_period_s"]["low"]
        assert (c["parameters"]["waveform"]["bit_period_s"] * c["parameters"]["waveform"]["n_bits"]
                <= table["duration_s_max"]["value"])
        assert validate_protocol(c).ok


def test_the_pulsed_species_is_the_largest_component_that_is_not_the_carrier(table):
    """The generic pulsed cylinder is mostly helium; helium is the balance, not the pulse."""
    composition = table["streams"]["pulsed"]["composition"]
    assert max(composition, key=composition.get) == rig.CARRIER
    assert rig.pulsed_species(table["streams"]) == "CO"


def test_the_forcing_dips_o2_while_the_pulse_is_open(mech, table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    y = rig.forcing(mech, cand, 0.05)
    co, o2 = y[:, mech.gas.index("CO")], y[:, mech.gas.index("O2")]
    assert o2.max() == pytest.approx(0.10, abs=1e-9)
    on = co >= 0.99 * co.max()
    c, p = cand["base_conditions"]["streams"]["continuous"]["sccm"], cand["base_conditions"]["streams"]["pulsed"]["sccm"]
    assert o2[on].min() == pytest.approx(0.10 * c / (c + p), rel=1e-2)
    # The smoothed CO is the kinetics library's own, untouched.
    from tcat_kinetics import waveform
    assert np.array_equal(co, waveform.synthesize(mech, cand["parameters"], cand["base_conditions"], 0.05)[:, mech.gas.index("CO")])


def test_a_box_candidate_passes_through_the_forcing_unchanged(mech, box):
    cand = design.candidate_grid(bounds=box)[0]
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
    below = 0.25 * table["response_constraints"]["plateau_min_mol_frac"]
    pred = np.full(len(y), below)
    r = rig.response(table, cand, y, pred, mech.gas)
    assert not r["admissible"] and "below the MS floor" in r["refusal"]
    assert r["plateau_product_mol_frac"] == pytest.approx(below)


def test_a_candidate_over_the_conversion_cap_is_refused_with_the_reason(mech, table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    y = _synthetic(mech, high=0.045)
    over = table["response_constraints"]["conversion_max"] + 0.05
    pred = np.where(y[:, mech.gas.index("CO")] > 0, 0.045 * over, 0.0)
    r = rig.response(table, cand, y, pred, mech.gas)
    assert not r["admissible"] and "isothermal" in r["refusal"]
    assert r["plateau_conversion"] == pytest.approx(over)


def test_a_candidate_inside_both_constraints_is_admitted(mech, table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    y = _synthetic(mech, high=0.045)
    pred = np.where(y[:, mech.gas.index("CO")] > 0, 0.045 * 0.05, 0.0)
    assert 0.045 * 0.05 > table["response_constraints"]["plateau_min_mol_frac"]
    assert 0.05 < table["response_constraints"]["conversion_max"]
    r = rig.response(table, cand, y, pred, mech.gas)
    assert r["admissible"] and r["refusal"] is None
    assert r["plateau_conversion"] == pytest.approx(0.05)


def test_a_table_without_constraints_admits_everything(mech, box):
    cand = design.candidate_grid(bounds=box)[0]
    r = rig.response(box, cand, _synthetic(mech), np.zeros(200), mech.gas)
    assert r == {"admissible": True, "refusal": None, "checked": False}


def _scores_on_the_generic_grid(mech, table, log10_scale):
    """Score a thinned generic grid against a small invented posterior.

    The posterior is built here: invented log10 constants for the example mechanism, an
    invented output scale, and a diagonal covariance over four of them. No store, no fit.
    """
    estimate = np.array([6.5, 1.8, 4.6, 1.4, 4.4, 5.3, 3.6, 1.8, log10_scale])
    free = [0, 1, 2, 6]
    covariance = np.diag([0.05, 0.03, 0.04, 0.5]) ** 2
    grid = rig.thin(rig.candidate_grid_streams(table, [450.0], seed=1), 6)
    return [design.score_candidate(
        mech, candidate, free_estimate=estimate, prior_covariance=covariance,
        free_indices=free, target_positions=[3], sigma2=1e-10, dt=0.05,
        bounds=design.parameter_bounds(mech), table=table) for candidate in grid]


def test_the_generic_table_ranks_a_design_for_a_posterior_at_low_conversion(mech, table):
    """The built-in table exists so the tool can be tried, so it must admit something
    on the kind of fit a first user has: a catalyst converting well under one percent,
    whose predicted product sits near 1e-4. An invented floor above that level refused
    every candidate, and the example table produced a refusal instead of a design."""
    scores = _scores_on_the_generic_grid(mech, table, log10_scale=-4.3)
    products = [s.response["plateau_product_mol_frac"] for s in scores]
    assert max(products) < 2e-4 and max(s.response["plateau_conversion"] for s in scores) < 0.01, (
        "the posterior is meant to sit at low conversion, with a product below 2e-4")
    admitted = [s for s in scores if s.response["admissible"]]
    assert admitted, "generic-example refused every candidate: " + "; ".join(
        sorted({s.response["refusal"] for s in scores}))
    best = min(admitted, key=lambda s: s.ds_log_det_v_targets)
    assert np.isfinite(best.ds_log_det_v_targets) and best.ds_gain > 1.0, "an admitted candidate is ranked"


def test_the_generic_floor_still_refuses_a_product_the_detector_could_not_see(mech, table):
    """Lowering the invented floor must not switch the constraint off: the same
    posterior with two decades less product is refused, with the reason."""
    scores = _scores_on_the_generic_grid(mech, table, log10_scale=-6.3)
    assert all(not s.response["admissible"] for s in scores)
    assert all("below the MS floor" in s.response["refusal"] for s in scores)
    assert all(s.ds_gain == 0.0 for s in scores), "a refused candidate carries no gain"


# ------------------------------------------------------------------ temperature window


def test_the_window_is_cut_where_the_floor_and_the_cap_cross(table):
    # product rises 10x per 100 K from 1e-6 at 293 K; conversion is product / 0.045
    def metrics(T):
        product = 1e-6 * 10 ** ((T - 293.15) / 100.0)
        return product, product / 0.045
    floor = table["response_constraints"]["plateau_min_mol_frac"]
    cap = table["response_constraints"]["conversion_max"]
    w = rig.temperature_window(table, metrics, tolerance_K=0.5)
    assert not w["empty"]
    assert w["low_K"] == pytest.approx(293.15 + 100.0 * np.log10(floor / 1e-6), abs=1.0)
    assert w["high_K"] == pytest.approx(293.15 + 100.0 * np.log10(cap * 0.045 / 1e-6), abs=1.5)
    assert w["low_K"] < w["high_K"]
    assert metrics(w["low_K"])[0] >= floor and metrics(w["high_K"])[1] <= cap


def test_the_bracket_is_the_furnace_cut_to_what_the_gas_tables_cover(table):
    lo, hi = rig.evaluable_temperatures(["CO", "O2", "CO2"])
    furnace = [table["temperature_K"]["low"], table["temperature_K"]["high"]]
    assert furnace[0] < lo and hi < furnace[1], "the generic furnace is wider than the gas tables at both ends"
    w = rig.temperature_window(table, lambda T: (1e-3, 0.05), evaluable_K=(lo, hi))
    assert w["bracket_K"] == [lo, hi] and w["furnace_K"] == furnace
    assert w["high_K"] == hi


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
    sc = table["schedule"]
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    up = rig.schedule(table, cand, 463.15)["ramp_min"]
    down = rig.schedule(table, cand, 483.15)["ramp_min"]
    assert up == pytest.approx(sc["heat_min_per_10K"]) and down == pytest.approx(sc["cool_min_per_10K"])
    assert up < down
    twenty = rig.schedule(table, cand, 453.15)["ramp_min"]
    assert up < twenty < 2 * up, "20 K takes more than 10 K and less than twice as long"
    assert rig.schedule(table, cand, 473.15)["ramp_min"] == 0.0


def test_the_run_time_is_the_sequence_plus_the_overhead(table):
    cand = rig.candidate_grid_streams(table, [473.15], seed=1)[0]
    wave = cand["parameters"]["waveform"]
    s = rig.schedule(table, cand, None)
    assert s["run_min"] == pytest.approx(wave["n_bits"] * wave["bit_period_s"] / 60.0
                                         + table["schedule"]["run_overhead_min"])
    assert s["ramp_min"] is None and s["total_min"] is None, "no rig temperature, no total"


def test_a_table_without_a_schedule_reports_the_run_and_no_total(box):
    cand = design.candidate_grid(bounds=box)[0]
    wave = cand["parameters"]["waveform"]
    s = rig.schedule(box, cand, 450.0)
    assert s["run_min"] == pytest.approx(wave["n_bits"] * wave["bit_period_s"] / 60.0)
    assert s["total_min"] is None


def test_the_information_rate_is_log_gain_per_hour():
    assert rig.information_rate(np.e, 60.0) == pytest.approx(1.0)
    assert rig.information_rate(1.0, 60.0) == pytest.approx(0.0)
    assert rig.information_rate(2.0, None) is None
    assert rig.information_rate(0.0, 60.0) is None


# ------------------------------------------------------------------ the box grid


def test_the_box_grid_respects_the_run_duration_cap(box):
    """A candidate longer than the table allows is pruned rather than silently truncated."""
    grid = design.candidate_grid(bounds=box)
    assert grid
    for candidate in grid:
        wave = candidate["parameters"]["waveform"]
        assert wave["bit_period_s"] * wave["n_bits"] <= box["duration_s_max"]["value"]
        assert wave["n_bits"] == 2 ** wave["register_length"] - 1


def test_every_box_candidate_validates_as_a_protocol(box):
    from tcat_data import validate_protocol

    for candidate in design.candidate_grid(bounds=box):
        report = validate_protocol(candidate)
        assert report.ok, report.render()


def test_the_box_grid_stamps_the_tables_base_conditions_on_every_candidate(box):
    base = box["base_conditions"]
    for candidate in design.candidate_grid(bounds=box):
        got = candidate["base_conditions"]
        assert got["pressure_kPa"] == base["pressure_kPa"]
        assert got["total_flow_sccm"] == base["total_flow_sccm"]
        assert got["feed_mol_frac"] == base["feed_mol_frac"]
        assert candidate["parameters"]["low_mol_frac"] == box["low_mol_frac"]["low"]


def test_the_box_grid_refuses_a_streams_table(table):
    with pytest.raises(ValueError, match="candidate_grid_streams"):
        design.candidate_grid(bounds=table)


# ------------------------------------------------------------------ the regression


def test_two_tables_give_two_grids(table, box):
    """The table is hashed, so it must be READ: two tables, two grids."""
    boxed = design.candidate_grid(bounds=box)
    streamed = rig.candidate_grid_streams(table, [473.15])
    assert boxed[0]["base_conditions"].get("streams") is None
    assert streamed[0]["base_conditions"]["streams"]
    assert boxed[0]["parameters"]["high_mol_frac"] != streamed[0]["parameters"]["high_mol_frac"]


def _box_axes(grid):
    return {
        "temperature": sorted({c["base_conditions"]["temperature_K"] for c in grid}),
        "period": sorted({c["parameters"]["waveform"]["bit_period_s"] for c in grid}),
        "register": sorted({c["parameters"]["waveform"]["register_length"] for c in grid}),
        "high": sorted({c["parameters"]["high_mol_frac"] for c in grid}),
        "low": sorted({c["parameters"]["low_mol_frac"] for c in grid}),
        "pressure": sorted({c["base_conditions"]["pressure_kPa"] for c in grid}),
        "flow": sorted({c["base_conditions"]["total_flow_sccm"] for c in grid}),
        "o2": sorted({c["base_conditions"]["feed_mol_frac"]["O2"] for c in grid}),
    }


@pytest.mark.parametrize("edit, axis", [
    (lambda t: t["temperature_K"].update(high=500.0), "temperature"),
    (lambda t: t["bit_period_s"].update(low=2.0), "period"),
    (lambda t: t["register_length"].update(high=5), "register"),
    (lambda t: t["high_mol_frac"].update(high=0.05), "high"),
    (lambda t: t["high_mol_frac"].update(grid=[0.02]), "high"),
    (lambda t: t["low_mol_frac"].update(low=0.001), "low"),
    (lambda t: t["duration_s_max"].update(value=60.0), "register"),
    (lambda t: t["base_conditions"].update(pressure_kPa=120.0), "pressure"),
    (lambda t: t["base_conditions"].update(total_flow_sccm=80.0), "flow"),
    (lambda t: t["base_conditions"].update(feed_mol_frac={"O2": 0.05}), "o2"),
])
def test_every_number_of_a_box_table_changes_the_grid(box_document, edit, axis):
    """A table entry that is hashed and not read is a limit claimed and not applied."""
    before = _box_axes(design.candidate_grid(bounds=rig.load_table(box_document)))
    edit(box_document)
    after = _box_axes(design.candidate_grid(bounds=rig.load_table(box_document)))
    assert after[axis] != before[axis], axis


def test_the_high_levels_default_to_three_across_the_box_and_follow_a_grid_when_given(box_document):
    plain = _box_axes(design.candidate_grid(bounds=rig.load_table(box_document)))
    assert plain["high"] == pytest.approx([0.01, 0.02, 0.03])
    box_document["high_mol_frac"]["grid"] = [0.012, 0.028]
    listed = _box_axes(design.candidate_grid(bounds=rig.load_table(box_document)))
    assert listed["high"] == [0.012, 0.028]


def test_a_contrast_feed_replaces_the_tables_co_feed(box):
    """The discrimination criterion's zero-oxygen dose is the same grid at another feed."""
    fed = design.candidate_grid(bounds=box)
    dosed = design.candidate_grid(bounds=box, feed_mol_frac={"O2": 0.0})
    assert len(fed) == len(dosed)
    assert {c["base_conditions"]["feed_mol_frac"]["O2"] for c in dosed} == {0.0}
    assert [c["parameters"] for c in fed] == [c["parameters"] for c in dosed]
