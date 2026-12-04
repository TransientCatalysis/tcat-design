"""The per-temperature design's prior: fit curvature PLUS each parameter's box.

The proper-prior rule on the path that lacked it. Ds is a determinant ratio, so
against a prior with near-null directions it measures distance from unbounded
rather than information: on a posterior from measured data every candidate
protocol reported an enormous gain on a target whose prior sd exceeded its whole
box.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from tcat_design import design
from tcat_kinetics import mechanism

EXAMPLES = Path(os.environ.get(
    "TCAT_STANDARD_EXAMPLES",
    Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"))
SPEC = EXAMPLES / "model-spec-co-ox-irreversible.json"


@pytest.fixture(scope="module")
def mech():
    if not SPEC.exists():
        # Refuse rather than skip: a design test that passes by not running
        # certifies nothing, and this one exists to catch a prior regression.
        pytest.fail(f"model spec not found at {SPEC}; set TCAT_STANDARD_EXAMPLES")
    return mechanism.from_document(json.loads(SPEC.read_text(encoding="utf-8")))


def _candidate(high=0.03):
    return {
        "protocol": "prbs",
        "parameters": {
            "species": "CO", "low_mol_frac": 0.0, "high_mol_frac": high,
            "waveform": {"form": "lfsr", "register_length": 4, "taps": [4, 3],
                         "seed": 1, "bit_period_s": 2.0, "n_bits": 15},
        },
        "base_conditions": {"temperature_K": 473.15, "pressure_kPa": 100.0,
                            "feed_mol_frac": {"O2": 0.2}},
    }


def _score(mech, target_sd, *, sigma2=1e-8):
    n = mech.n_constants + 1
    estimate = np.array([6.5, 1.8, 4.6, 1.4, 4.4, 5.3, 3.6, 1.8, -3.8])[:n]
    free = [0, 1, 2, 6]                          # k1, k_1, k2, k4
    cov = np.diag([0.05, 0.03, 0.04, target_sd]) ** 2
    return design.score_candidate(
        mech, _candidate(), free_estimate=estimate, prior_covariance=cov,
        free_indices=free, target_positions=[3], sigma2=sigma2, dt=0.05,
        bounds=design.parameter_bounds(mech))


def test_an_unlocated_targets_gain_does_not_depend_on_how_unbounded_the_fit_said_it_was(mech):
    """Once the fit's variance exceeds the box, the box is what bounds the
    target, so a 52.8-decade and a 1e6-decade prior sd must score the same.
    Without the box the gain grew with the fit's variance, which is the
    distance-from-unbounded signature."""
    # At 52.8 decades the fit still holds ~1% of the box's precision, so the
    # two agree to that, not to rounding.
    wide = _score(mech, 52.8).ds_gain
    absurd = _score(mech, 1e6).ds_gain
    assert np.isclose(wide, absurd, rtol=0.02), (wide, absurd)


def test_a_huge_variance_does_not_erase_the_well_determined_constants(mech):
    """pinv's relative cutoff drops the SMALLEST variances once one variance is
    huge -- the best-determined directions. Measured with pinv: the gain fell
    as the target sd grew from 1e3 to 1e6. The eigen-inverse
    keeps them, so the gain is monotone and converges."""
    gains = [_score(mech, sd).ds_gain for sd in (1e2, 1e3, 1e6, 1e9)]
    assert all(b >= a * (1 - 1e-6) for a, b in zip(gains, gains[1:])), gains
    assert np.isclose(gains[-2], gains[-1], rtol=1e-4), gains


def test_the_box_never_claims_more_than_the_box_and_the_data_together(mech):
    """The gain is a ratio against the BOX-capped prior variance: it can be
    large only if the candidate informs the target, and it is finite."""
    score = _score(mech, 52.8)
    assert np.isfinite(score.ds_gain) and score.ds_gain >= 1.0


def test_a_candidate_that_informs_the_target_still_shows_a_gain(mech):
    """The box must bound the prior, not flatten the criterion: sharper data
    (smaller sigma^2) gives a strictly larger gain on the same candidate."""
    noisy = _score(mech, 52.8, sigma2=1e-6).ds_gain
    sharp = _score(mech, 52.8, sigma2=1e-10).ds_gain
    assert sharp > noisy > 1.0


def test_bayesian_prior_is_the_fit_precision_plus_the_box():
    lower = np.array([-8.0, -8.0, -6.0])
    upper = np.array([8.5, 13.0, -1.5])
    cov = np.diag([0.1, 1e4, 0.2]) ** 2
    f_prior, v_prior, basis = design.bayesian_prior(cov, lower, upper, [0, 1, 2])
    assert np.allclose(basis, np.eye(3)), "a full-rank covariance holds no direction"
    box_var = ((upper - lower) / (2 * 1.96)) ** 2
    assert np.allclose(np.diag(f_prior), 1 / np.diag(cov) + 1 / box_var)
    assert np.allclose(v_prior @ f_prior, np.eye(3))
    # The unlocated parameter's prior variance is capped by its box.
    assert v_prior[1, 1] < box_var[1] * 1.0001


def test_score_candidate_requires_the_bounds(mech):
    """No default: a default that silently dropped the box would reintroduce
    the defect this fixes."""
    n = mech.n_constants + 1
    with pytest.raises(TypeError):
        design.score_candidate(mech, _candidate(), free_estimate=np.zeros(n),
                               prior_covariance=np.eye(n), free_indices=list(range(n)),
                               target_positions=[0], sigma2=1e-8, dt=0.05)


def test_the_design_prior_box_is_the_scale_box_the_fit_recorded(mech):
    """The scale's box is read from the run's `scale_policy`, not the fixed default:
    the fitter centres it on the record's physical value, and a prior box the fit was
    not refused outside of is a second, drifting copy."""
    lower, upper = design.parameter_bounds(mech, {"policy": "fitted", "bounds": [-3.0, 1.5]})
    assert (lower[-1], upper[-1]) == (-3.0, 1.5)
    default_lower, default_upper = design.parameter_bounds(mech)
    assert (default_lower[-1], default_upper[-1]) != (-3.0, 1.5)
    assert np.array_equal(lower[:-1], default_lower[:-1])

