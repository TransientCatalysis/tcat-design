"""`tcat-design` end to end on the per-temperature path, against a posterior built here.

A small store is assembled in the test: a three-step Langmuir-Hinshelwood mechanism, and
a fit artifact at two temperatures whose report, model document and provenance have the
shapes tcat-fit writes. Every number is INVENTED; none comes from a measurement. The
tool then runs in-process through its own command line."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tcat_design import cli
from tcat_tool.sdk.store.local import LocalStore

SPEC_ID = "spec-toy-lh-2026-01-01-0a0b0c"
FIT_ID = "fit-toy-2026-01-01-0d0e0f"
FIT_SOLVER = "backward-euler-damped-20x20"     # deliberately not the kinetics default
FIT_DT = 0.1

SPEC = {
    "schema_version": "0.9.0", "spec_id": "toy-lh", "family": "microkinetic",
    "name": "toy three-step Langmuir-Hinshelwood", "parameter_transform": "log10",
    "mechanism": {
        "sites": [{"name": "*", "density": 1.0}],
        "gas": [{"name": "CO"}, {"name": "O2"}, {"name": "CO2"}],
        "adsorbates": [{"name": "CO*", "site": "*", "composition": {"C": 1, "O": 1}},
                       {"name": "O*", "site": "*", "composition": {"O": 1}}],
        "steps": [{"equation": "CO + * -> CO*", "name": "R1", "reversible": True},
                  {"equation": "O2 + 2 * -> 2 O*", "name": "R2", "reversible": True},
                  {"equation": "CO* + O* -> CO2 + 2 *", "name": "R3", "reversible": True}],
        "activity_basis": "mole_fraction", "gas_constant_J_per_mol_K": 8.314},
    "free_parameters": [
        {"name": "k1", "bounds": [4.0, 13.5]}, {"name": "k_1", "bounds": [2.0, 13.0]},
        {"name": "k2", "bounds": [-2.0, 6.0]}, {"name": "k_2", "bounds": [-16.0, -2.0]},
        {"name": "k3", "bounds": [0.0, 9.0]}, {"name": "k_3", "bounds": [-16.0, -2.0]}],
}
CONSTANTS = ["k1", "k_1", "k2", "k_2", "k3", "k_3"]


def _run(label, temperature_K, k1):
    sd = np.array([1.0e3, 1.0e3, 0.01, 0.0, 0.5, 0.0, 0.0])
    cov = np.diag(sd ** 2)
    cov[0, 1] = cov[1, 0] = (1.0 - 1e-12) * sd[0] * sd[1]
    return {"label": label, "temperature_K": temperature_K, "constants": CONSTANTS,
            "log10_k": [k1, k1 - 2.5, 0.2, -12.0, 3.5, -16.0], "log10_scale": -1.8,
            "pinned": {"log10_scale": -1.8}, "covariance": cov.tolist(), "n_points": 600,
            "residual_sum_of_squares": 6e-8, "r_squared": 0.99,
            "geometry": {"free": ["k1", "k_1", "k2", "k_2", "k3"], "refused_by_guard": ["k_3"],
                         "rank": 3, "flat_directions": [{"k_2": -1.0}]}}


def _commit(store, artifact_id, files, parameters=None, inputs=()):
    work = store.root / ".t" / artifact_id
    work.mkdir(parents=True)
    for name, document in files.items():
        (work / name).write_text(json.dumps(document), encoding="utf-8")
    (work / "provenance.json").write_text(json.dumps({
        "artifact_id": artifact_id, "tool": {"name": "tcat-test"}, "inputs": list(inputs),
        "parameters": dict(parameters or {})}), encoding="utf-8")
    store.put(work, artifact_id, durability="ephemeral")


@pytest.fixture
def toy_store(tmp_path, box_document, write_table):
    store = LocalStore(tmp_path / "store")
    _commit(store, SPEC_ID, {"model-spec.json": SPEC})
    report = {"family": "microkinetic", "spec_id": "toy-lh", "n_free_constants": 6,
              "constants": CONSTANTS, "runs": [_run("toy-440", 440.0, 9.4),
                                               _run("toy-460", 460.0, 9.2)]}
    model = {"architecture": {"mechanism_ref": f"art://{SPEC_ID}"}}
    _commit(store, FIT_ID, {"report.json": report, "model.json": model},
            parameters={"dt": FIT_DT, "solver": FIT_SOLVER, "censoring": "ignore"},
            inputs=[SPEC_ID])
    table = dict(box_document, temperature_K={"low": 430.0, "high": 470.0, "derivation": "invented"},
                 bit_period_s={"low": 1.0, "high": 2.0, "derivation": "invented"},
                 register_length={"low": 3, "high": 4, "derivation": "invented"},
                 duration_s_max={"value": 30.0, "derivation": "invented"})
    return store, write_table(table)


def _design(store, table, *extra):
    return cli.DESIGN.main(["--in", FIT_ID, "--bounds", str(table), "--n-candidates", "6",
                            "--store", str(store.root), "--ephemeral", *extra])


def test_the_per_temperature_path_designs_at_fitted_temperatures_each_against_its_own_run(
        toy_store, monkeypatch, capsys):
    store, table = toy_store
    from tcat_kinetics import integrate

    solvers = []
    real = integrate.compile_integrator
    monkeypatch.setattr(cli.kint, "compile_integrator",
                        lambda mech, solver=integrate.DEFAULT_SOLVER: solvers.append(solver)
                        or real(mech, solver))
    assert _design(store, table) == 0
    aid = capsys.readouterr().out.strip()
    out = store.path_for(aid)
    report = json.loads((out / "design-report.json").read_text())

    # the forward model is the fit's, and it is the one that ran
    assert solvers == [FIT_SOLVER]
    assert report["forward_model"] == {"solver": FIT_SOLVER, "dt_s": FIT_DT,
                                       "observed_species": "CO2",
                                       "observed_species_from":
                                           "tcat-fit's fitted channel (the report records none)"}
    # candidates only at fitted temperatures, each scored against that temperature's run
    by_run = {"toy-440": 440.0, "toy-460": 460.0}
    assert report["ranking"]
    for row in report["ranking"]:
        assert by_run[row["run"]] == pytest.approx(row["temperature_C"] + 273.15)
    assert report["temperature_grid"]["designed_at_K"] == [440.0, 460.0]
    # the fit's held set and the identifiable combination, never a pin
    assert "pinned" not in report
    block = report["blocks"][0]
    assert [c["name"] for c in block["combinations"]] == ["log10(k1/k_1)"]
    assert {h["name"] for h in block["held"]} == {"log10_scale", "log10_k_2", "log10_k_3"}
    assert block["ds_targets"] and set(block["ds_targets"]) <= {c["name"] for c in block["coordinates"]}
    # ranked by the criterion's own per-target gain, best first
    gains = [row["ds_gain_per_target"] for row in report["ranking"]]
    assert gains == sorted(gains, reverse=True)
    protocol = json.loads((out / "protocol.json").read_text())
    assert protocol["base_conditions"]["temperature_K"] in (440.0, 460.0)


def test_a_fit_observing_a_gas_the_mechanism_lacks_is_refused_by_name(toy_store, capsys):
    store, table = toy_store
    report_path = store.path_for(FIT_ID) / "report.json"
    report = json.loads(report_path.read_text())
    report["observed_species"] = "N2O"
    report_path.write_text(json.dumps(report))
    assert _design(store, table) == 2
    assert "N2O" in capsys.readouterr().err


def test_a_second_input_outside_discrimination_is_refused(toy_store, capsys):
    store, table = toy_store
    assert _design(store, table, "--in", FIT_ID) == 2
    assert "max-discrimination" in capsys.readouterr().err


def test_a_protocol_other_than_prbs_is_refused(toy_store, capsys):
    store, table = toy_store
    assert _design(store, table, "--protocol", "step") == 2
    assert "protocol" in capsys.readouterr().err


@pytest.mark.parametrize("param", ["dt=0.01", "solver=kvaerno3-diffrax-rtol1e-3", "nonsense=1"])
def test_an_unknown_param_is_refused_at_planning(toy_store, capsys, param):
    """`dt` used to be hashed and passed to the simulator; the forward model is the
    fit's now, and a dry run must not hand out an id the run would refuse."""
    store, table = toy_store
    code = cli.DESIGN.main(["--in", FIT_ID, "--bounds", str(table), "--dry-run",
                            "--store", str(store.root), "--param", param])
    assert code == 2
    assert "unknown parameter" in capsys.readouterr().err


def test_rig_temperature_is_refused_under_discrimination(toy_store, capsys):
    store, table = toy_store
    assert _design(store, table, "--in", FIT_ID, "--criterion", "max-discrimination",
                   "--rig-temperature-k", "450") == 2
    assert "rig_temperature_k" in capsys.readouterr().err


def test_a_product_constraint_on_another_species_is_refused():
    from tcat_tool.sdk.contract import ToolError

    with pytest.raises(ToolError, match="response_constraints.product"):
        cli._check_product({"response_constraints": {"product": "CO2"}}, "CO")
    cli._check_product({"response_constraints": {"product": "CO2"}}, "CO2")
    cli._check_product({}, "CO")


def test_a_time_aware_ranking_reads_the_criterions_own_gain():
    """The time-aware branch ranked every criterion by the Ds gain."""
    from types import SimpleNamespace

    def score(ds, d):
        return SimpleNamespace(ds_gain_per_target=ds, d_gain_per_parameter=d, e_gain=1.0,
                               candidate={"parameters": {"waveform": {"n_bits": 7,
                                                                      "bit_period_s": 1.0}},
                                          "base_conditions": {"temperature_K": 450.0}})
    a, b = score(ds=3.0, d=1.1), score(ds=1.1, d=3.0)
    table = {"schedule": {"heat_min_per_10K": 1.0, "cool_min_per_10K": 1.0,
                          "ramp_exponent": 1.0, "run_overhead_min": 1.0, "refit_min": 1.0}}
    ranked, how = cli._rank([a, b], "d-optimal", table, 450.0)
    assert ranked[0] is b and "d_gain_per_parameter" in how
    ranked, how = cli._rank([a, b], "ds-optimal", table, 450.0)
    assert ranked[0] is a and "ds_gain_per_target" in how


def test_the_budget_is_read_although_it_is_not_hashed():
    """`design_budget_s` is excluded from the hashed parameters, so reading it from
    them (as the joint path did) ignored every budget anyone passed."""
    from types import SimpleNamespace

    ctx = SimpleNamespace(parameters={}, args=SimpleNamespace(params=[("design_budget_s", 5)]))
    assert cli._budget_s(ctx) == 5.0
    assert cli._budget_s(SimpleNamespace(parameters={}, args=SimpleNamespace(params=[]))) == 900.0


def test_the_observed_species_is_read_from_the_list_tcat_fit_writes(toy_store, capsys):
    """tcat-fit writes `observed_species` as a LIST at the report's top level (the
    joint path always did); read as a single species it was never in the mechanism,
    so every joint fit was refused as observing a gas the mechanism lacks."""
    store, table = toy_store
    report_path = store.path_for(FIT_ID) / "report.json"
    report = json.loads(report_path.read_text())
    report["observed_species"] = ["CO2"]
    report_path.write_text(json.dumps(report))
    assert _design(store, table) == 0
    out = store.path_for(capsys.readouterr().out.strip())
    forward = json.loads((out / "design-report.json").read_text())["forward_model"]
    assert forward["observed_species"] == "CO2"
    assert forward["observed_species_from"] == "the fit's report"


def test_the_observed_species_is_read_from_the_runs_when_the_top_level_is_absent(toy_store, capsys):
    store, table = toy_store
    report_path = store.path_for(FIT_ID) / "report.json"
    report = json.loads(report_path.read_text())
    for run in report["runs"]:
        run["observed_species"] = "N2O"
    report_path.write_text(json.dumps(report))
    assert _design(store, table) == 2
    assert "N2O" in capsys.readouterr().err


def test_a_fit_that_scored_several_species_is_refused_by_name(toy_store, capsys):
    store, table = toy_store
    report_path = store.path_for(FIT_ID) / "report.json"
    report = json.loads(report_path.read_text())
    report["observed_species"] = ["CO", "CO2"]
    report_path.write_text(json.dumps(report))
    assert _design(store, table) == 2
    assert "observed_species" in capsys.readouterr().err
