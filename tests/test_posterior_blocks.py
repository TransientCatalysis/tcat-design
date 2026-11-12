"""The per-temperature posterior as the design reads it: the fit's free set, its held
set, one coordinate per degree of freedom, and directions the fit held kept held.

Every posterior here is INVENTED in the test (log10 constants, covariances); none
comes from a measurement."""

from __future__ import annotations

import numpy as np
import pytest

from tcat_design import criteria, design

CONSTANTS = ["k1", "k_1", "k2", "k_2", "k3", "k_3"]


def _run(*, label="r-450", temperature_K=450.0, covariance=None, pinned=None, geometry=None):
    """A per-temperature run block in the shape tcat-fit writes."""
    if covariance is None:
        sd = np.array([1.0e3, 1.0e3, 0.01, 0.0, 0.5, 0.0, 0.0])
        cov = np.diag(sd ** 2)
        # k1 and k_1 are one degree of freedom: correlation 1 - 1e-12, so their
        # difference (log10 K1) is well determined while each alone is not.
        cov[0, 1] = cov[1, 0] = (1.0 - 1e-12) * sd[0] * sd[1]
        covariance = cov
    return {
        "label": label, "temperature_K": temperature_K, "constants": CONSTANTS,
        "log10_k": [9.3, 6.8, 0.2, -12.0, 3.5, -16.0], "log10_scale": -1.8,
        "pinned": {"log10_scale": -1.8} if pinned is None else pinned,
        "covariance": covariance.tolist(), "n_points": 1000,
        "residual_sum_of_squares": 1e-7, "r_squared": 0.99,
        "geometry": geometry if geometry is not None else {
            "free": ["k1", "k_1", "k2", "k_2", "k3"], "refused_by_guard": ["k_3"],
            "rank": 3, "flat_directions": [{"k_2": -1.0}]},
    }


def test_a_correlated_pair_is_designed_on_as_its_identifiable_combination():
    """Not one member with the other pinned: a gain on k1 conditional on pinning
    k_1 was the pin's, reported as the experiment's (a gain of millions on a
    posterior whose K1 the data already held)."""
    block = design.block_from_run(_run())
    assert [c["name"] for c in block.combinations] == ["log10(k1/k_1)"]
    assert block.combinations[0]["unresolved"] == "log10(k1*k_1)"
    names = [c["name"] for c in block.coordinates]
    assert "log10_k1" not in names and "log10_k_1" not in names
    assert "log10(k1/k_1)" in names


def test_what_the_fit_held_is_reported_as_held_with_its_reason():
    block = design.block_from_run(_run())
    held = {h["name"]: h["reason"] for h in block.held}
    assert "pinned" in held["log10_scale"]
    assert "guard" in held["log10_k_3"]
    # zero variance in the guarded covariance is a hold, not knowledge
    assert "zero variance" in held["log10_k_2"]
    assert not any("no information" in r for r in held.values())
    assert [block.names[i] for i in block.free] == ["log10_k1", "log10_k_1", "log10_k2", "log10_k3"]


def test_a_constant_determined_only_through_an_unidentified_held_scale_is_its_product():
    """k2 has a variance of a hundredth of a decade on this run, but only because the
    run held a scale the anchor did not identify (`conditional_on`). It stays a
    coordinate -- holding it would drop a nuisance the candidate's information must be
    shared with, and credit the experiment with the hold (a gain of 16 per target where
    the honest one was under 2, on the example) -- and it is named as the product the
    data fixes, read from the fit's sensitivity, never as k2."""
    run = _run()
    run["conditional_on"] = {"k2": ["log10_scale"]}
    run["held_scale"] = {"scale_sensitivity": [0.0, 0.0, -1.0, 0.0, 0.0, 0.0]}
    block = design.block_from_run(run)
    names = [c["name"] for c in block.coordinates]
    assert "log10(k2*scale)" in names and "log10_k2" not in names
    combination = next(c for c in block.combinations if c["name"] == "log10(k2*scale)")
    assert combination["coefficients"] == {"log10_k2": 1.0, "log10_scale": 1.0}
    assert "conditional_on" in combination["from"]
    assert combination["unresolved"] == "log10(k2/scale)"
    assert "log10_k2" in [block.names[i] for i in block.free]
    assert not any(h["name"] == "log10_k2" for h in block.held)
    # without the mark, the same run names the coordinate k2 (right under a scale held
    # at its physical value, where k2 itself is what is determined)
    assert "log10_k2" in [c["name"] for c in design.block_from_run(_run()).coordinates]


def test_a_conditional_constant_without_its_sensitivity_is_refused_by_name():
    run = _run()
    run["conditional_on"] = {"k2": ["log10_scale"]}
    with pytest.raises(ValueError, match="scale_sensitivity"):
        design.block_from_run(run)


def test_the_free_set_is_the_fits_geometry_not_the_covariance():
    """A parameter with a perfectly good variance that the fit's geometry did not
    leave free is held: the fit's determination wins."""
    geometry = {"free": ["k1", "k_1", "k2"], "refused_by_guard": [], "rank": 2}
    block = design.block_from_run(_run(geometry=geometry))
    assert [block.names[i] for i in block.free] == ["log10_k1", "log10_k_1", "log10_k2"]
    assert any(h["name"] == "log10_k3" and "free set" in h["reason"] for h in block.held)


def test_a_two_constant_flat_direction_in_the_geometry_is_one_coordinate():
    sd = np.array([0.1, 0.1, 50.0, 0.0, 0.3, 0.0, 50.0])
    cov = np.diag(sd ** 2)
    cov[2, 6] = cov[6, 2] = -0.5 * sd[2] * sd[6]          # not correlated enough by itself
    geometry = {"free": ["k1", "k_1", "k2", "k3", "log10_scale"], "refused_by_guard": [],
                "rank": 3, "flat_directions": [{"k2": -1.0, "log10_scale": 1.0}]}
    block = design.block_from_run(_run(covariance=cov, pinned={}, geometry=geometry))
    assert [c["name"] for c in block.combinations] == ["log10(k2*scale)"]
    assert block.combinations[0]["from"] == "the fit's flat direction"


def test_information_along_a_direction_the_fit_held_earns_no_gain():
    """The guarded covariance writes ZERO variance along what the fit did not
    determine. Read as box-only (an inverse that drops the direction, then adds
    the box), a candidate informing that direction reported an enormous gain."""
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    cov = q[:, :2] @ np.diag([0.04, 0.09]) @ q[:, :2].T     # third direction held
    lower, upper = np.full(3, -8.0), np.full(3, 8.0)
    f_prior, v_prior, basis = criteria.bayesian_prior(cov, lower, upper, [0, 1, 2])
    assert basis.shape == (3, 2)
    held = q[:, 2]
    jac = 100.0 * held[None, :]                             # the candidate sees only that
    target = np.eye(3)[[0]]
    crit = criteria.posterior_criteria(f_prior, v_prior, basis.T @ (jac.T @ jac) @ basis,
                                       target @ basis)
    assert crit["ds_gain"] == pytest.approx(1.0, abs=1e-6)


def test_a_huge_variance_does_not_erase_a_small_one_in_the_shared_inverse():
    cov = np.diag([1e12, 1e-6, 4e-4])
    f = criteria._precision(cov)
    assert np.allclose(np.diag(f), 1.0 / np.diag(cov), rtol=1e-9)


def test_blocks_are_one_per_fitted_temperature_and_name_the_run_used():
    report = {"runs": [_run(label="a-440", temperature_K=440.0),
                       _run(label="b-440", temperature_K=440.0),
                       _run(label="a-460", temperature_K=460.0)]}
    report["runs"][1]["geometry"] = dict(report["runs"][1]["geometry"], rank=4)
    blocks = design.posterior_blocks(report)
    assert [(b.label, b.temperature_K) for b in blocks] == [("b-440", 440.0), ("a-460", 460.0)]
    assert blocks[0].other_runs == ["a-440"]


def test_the_gains_the_ranking_reads_are_per_dimension():
    f_prior = np.eye(2)
    v_prior = np.eye(2)
    crit = criteria.posterior_criteria(f_prior, v_prior, np.diag([3.0, 0.0]), np.eye(2))
    assert crit["ds_gain"] == pytest.approx(4.0)
    assert crit["ds_gain_per_target"] == pytest.approx(2.0)
    assert crit["d_gain_per_parameter"] == pytest.approx(2.0)
    assert crit["e_gain"] == pytest.approx(1.0)


def test_the_greedy_campaign_runs_on_the_priors_own_subspace():
    """The joint path's sequence accumulates information in the coordinates the prior
    is written in: with a held direction, information along it changes nothing."""
    from types import SimpleNamespace

    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    cov = q[:, :2] @ np.diag([0.04, 0.09]) @ q[:, :2].T
    result = SimpleNamespace(covariance=cov, names=("a", "b", "c"))
    lower, upper = np.full(3, -8.0), np.full(3, 8.0)
    f_prior, _v, basis = criteria.bayesian_prior(cov, lower, upper, [0, 1, 2])
    along_held = 1e4 * np.outer(q[:, 2], q[:, 2])
    along_a = 1e2 * np.outer(np.eye(3)[0], np.eye(3)[0])
    scored = [{"information": along_held, "name": "held"}, {"information": along_a, "name": "a"}]
    chosen, final_sd = criteria.greedy_campaign(result, scored, targets=[0], tau=1.0, n_runs=2,
                                                free=[0, 1, 2], f_prior=f_prior, basis=basis)
    assert chosen[0]["name"] == "a"
    assert chosen[1]["cumulative_gain_per_target"] >= chosen[0]["cumulative_gain_per_target"]
    assert np.isfinite(final_sd).all()


def test_a_coefficient_that_rounds_to_one_is_named_without_a_power():
    """A pair found from the covariance has coefficients like 0.9999987, which once
    printed as `log10(k2*scale^1)`."""
    assert design._combination_name({"log10_k2": 1.0, "log10_scale": 0.9999987}) == "log10(k2*scale)"
    assert design._combination_name({"log10_k1": 1.0, "log10_k3": -0.5}) == "log10(k1/k3^0.5)"


def test_a_posterior_block_carries_its_runs_scale_policy():
    """`block_from_run` keeps the run's `scale_policy`, which is where the design's
    per-block prior box is read from (`design.parameter_bounds`)."""
    run = _run()
    run["scale_policy"] = {"policy": "fitted", "bounds": [-3.0, 1.5]}
    block = design.block_from_run(run)
    assert block.scale_policy == {"policy": "fitted", "bounds": [-3.0, 1.5]}
    assert design.block_from_run(_run()).scale_policy == {}
