"""Model-based design of experiments over PRBS candidates.

The shape follows the group's own MBDoE paper (Yonge et al., IECR 2024) with the
corrections the registries record:

- Information matrices are BAYESIAN-AUGMENTED (F_prior + F_candidate), because
  the raw F on this fit is rank-deficient by seven-plus decades and an
  unaugmented determinant ties every candidate at -inf.
- Sensitivities are exact `jax.jacfwd` through the same differentiable forward
  model the fit uses -- not finite differences beside a Hessian, which was the
  paper's structural asymmetry.
- The prototype recipe is FIX-AND-DESIGN (per AJM, from the paper's practice):
  when a parameter's sensitivity is too low or it is linearly correlated with
  another, pin it at the current estimate and design for the rest. The fitted
  covariance names the pins for free.
- Criteria are stated in the registry's sign convention: MINIMIZE scalars of
  the posterior covariance V = F^-1. Internally log-determinants are used so a
  near-singular matrix degrades to a ranking, never to NaN.

Everything here is pure computation over things the fit already emits; the tool
wrapper in tools.py handles artifacts and provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from tcat_kinetics import integrate as _int
from tcat_kinetics import waveform
from tcat_kinetics.data import LOG10_SCALE_BOUNDS, constant_bounds

from .criteria import box_information
from . import rig

# ---------------------------------------------------------------- bounds

#: PROTOTYPE design bounds, derived from the observed envelope of the real
#: campaigns rather than from reactor limits nobody has supplied. Each entry
#: records its derivation. To be superseded by Rioux-lab limits (MFC range, valve
#: minimum dwell, furnace limits); the sign-off swaps numbers, not code. The
#: sign-off ARRIVED on 2026-10-08 (Dataerai `experimental_data/PSU/RIG.md`): room T to
#: 500 C with the practical limits set by the MS floor and the ~10% conversion rule,
#: 1 s valve floor with no ceiling, two premixed streams each variable ±50%. The
#: successor table (`rioux-2026-10-08`) is owed; this one stays, hashed by name. The
#: whole table is hashed into every design artifact, so revised bounds produce
#: distinguishable designs.
PROTOTYPE_BOUNDS = {
    "_provenance": (
        "PROTOTYPE, derived 2026-08-25 from the observed envelope of the "
        "B27-B30 campaigns in tcat-data-psu-coox. Pending Rioux-lab sign-off."
    ),
    "bit_period_s": {
        "low": 1.0, "high": 12.0,
        "derivation": "lower: 1 s is ~3x the nominal 283.82 ms MS scan cycle "
                      "plus the ~0.07 s residence time, so every level is "
                      "resolved by at least two full scans (the B29 valve "
                      "itself held dwells down to 0.3 s -- this floor is what "
                      "the MS resolves, not what the valve can do); upper: the "
                      "'6sMAX' labels bound what the valve hardware "
                      "demonstrably did, doubled.",
    },
    "register_length": {
        "low": 4, "high": 7,
        "derivation": "upper: 2^7-1 bits is the longest register that fits the "
                      "run-duration cap at short bit periods; duration_s_max "
                      "prunes any (period, register) pair over 400 s.",
    },
    "high_mol_frac": {
        "low": 0.010, "high": 0.035,
        "derivation": "the measured CO envelope across all campaigns peaks at "
                      "0.0368; capped just inside what the MFCs demonstrably "
                      "delivered.",
    },
    "low_mol_frac": {
        "low": 0.0, "high": 0.005,
        "derivation": "measured CO baselines sit at or below 0.005.",
    },
    "temperature_K": {
        "low": 459.15, "high": 513.15,
        "derivation": "lower: 186 C, this campaign's (B29's) own lowest "
                      "temperature; upper: 240 C, the rig's demonstrated "
                      "maximum (batch B27 ran 230 and 240 C). Nothing on this "
                      "rig has run outside 181-240 C.",
    },
    "duration_s_max": {
        "value": 400.0,
        "derivation": "longest observed run is ~365 s; candidates whose "
                      "bit_period * n_bits exceed this are pruned.",
    },
}


# ---------------------------------------------------------------- pinning


@dataclass
class Pin:
    name: str
    index: int
    reason: str


def select_pins(covariance, names, *, r_threshold=0.95, sensitivity_floor=1e-8):
    """Which parameters to fix before designing, and why.

    Two screens, both read off the fitted covariance the ensemble already
    carries: (1) a near-perfect correlation pair is one degree of freedom
    wearing two names -- pin the member with the larger marginal variance and
    design for the other; (2) a parameter with essentially zero marginal
    variance information (flat sensitivity) contributes a null direction. Both
    are Yonge's fix-and-design practice made mechanical.
    """
    cov = np.asarray(covariance, dtype=float)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    pins: dict[int, Pin] = {}

    denominator = np.outer(sd, sd)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(denominator > 0, cov / denominator, 0.0)

    n = len(names)
    for i in range(n):
        for j in range(i + 1, n):
            if abs(corr[i, j]) < r_threshold or i in pins or j in pins:
                continue
            victim = i if sd[i] >= sd[j] else j
            keeper = j if victim == i else i
            pins[victim] = Pin(
                names[victim], victim,
                f"|r| = {abs(corr[i, j]):.3f} with {names[keeper]}: one degree of "
                f"freedom wearing two names; pinned the wider marginal "
                f"(sd {sd[victim]:.2f} vs {sd[keeper]:.2f} decades)",
            )

    for i in range(n):
        if i not in pins and sd[i] < sensitivity_floor:
            pins[i] = Pin(names[i], i,
                          f"marginal sd {sd[i]:.2e} decades: the fit carried no "
                          "information about it, so no local design can either")
    return sorted(pins.values(), key=lambda p: p.index)


# ---------------------------------------------------------------- criteria


@dataclass
class DesignScore:
    candidate: dict
    log_det_v_post: float          # bayesian-d: minimize
    ds_log_det_v_targets: float    # ds over targets: minimize
    e_max_eig_v: float             # e: minimize
    dir_ratio: float               # triage: candidates with DIR << 1 are inert
    ds_gain: float                 # det(V_prior[t])/det(V_post[t]), >= 1
    predicted: dict = field(default_factory=dict)
    #: `rig.response`: the table's constraints read on the predicted trace. A candidate
    #: refused there never had its Jacobian computed and carries inf criteria.
    response: dict = field(default_factory=dict)


def _log_det(matrix):
    sign, value = np.linalg.slogdet(matrix)
    return float(value) if sign > 0 else float("inf")


def parameter_bounds(mech):
    """(lower, upper) over the full fitted vector: the constants, then the scale.

    The same bounds the fitter enforces (`data.constant_bounds` from the
    specification, `LOG10_SCALE_BOUNDS` for the site-count scale), so the box a
    design treats as prior knowledge is exactly the box the fit was refused
    outside -- not a second, drifting copy.
    """
    kb = constant_bounds(mech)
    lower = np.concatenate([kb[:, 0], [LOG10_SCALE_BOUNDS[0]]])
    upper = np.concatenate([kb[:, 1], [LOG10_SCALE_BOUNDS[1]]])
    return lower, upper


def _precision(covariance):
    """Inverse of a covariance, dropping only NON-POSITIVE variance directions.

    Not `np.linalg.pinv`, whose cutoff (1e-15 x the largest singular value)
    discards the SMALLEST variances -- the best-determined directions, which
    carry the largest precision. With one unlocated parameter at variance 1e12
    the cutoff reaches 1e-3 and every well-determined constant loses its
    information: measured 2026-09-24, a Ds gain that had converged to 7.88e4 as
    the target's prior sd grew fell to 6.89e4 at sd 1e6. A variance that is
    merely huge is a direction with near-zero precision, which the eigen-inverse
    represents exactly; the box then bounds it.
    """
    cov = np.asarray(covariance, dtype=float)
    w, vecs = np.linalg.eigh(0.5 * (cov + cov.T))
    keep = w > 0
    return (vecs[:, keep] / w[keep]) @ vecs[:, keep].T


def bayesian_prior(prior_covariance, lower, upper, free_indices):
    """(F_prior, V_prior) on the free set: the fit's curvature PLUS each box.

    THE ONE DEFINITION of the per-temperature design's prior, shared by
    `score_candidate` (predicted gain) and the closed DoE loop (realized gain),
    because a predicted and a realized gain computed against different priors
    are different quantities that happen to share a name.

    Why the box: Ds is a determinant RATIO, so it is a number about information
    only if the prior it divides by is proper -- fragile 44, fixed on the joint
    path by `criteria.box_information` and, until 2026-09-24, missing here.
    Measured on the notebook-1 posterior (B29 200 C, irreversible spec): the
    single Ds target k4 entered with prior sd 52.8 decades, wider than its whole
    21-decade box, so every one of 45 protocols reported a "gain" of 7.6e5 to
    6.6e7 -- distance from unbounded, not information. With the box the gains
    fall ~100x (7.8e3 to 6.8e5). The ranking on that grid did not change
    (Spearman 1.0000), so the defect was in every reported magnitude rather
    than in that decision; nothing guarantees the ranking survives on another
    posterior, which is why the magnitudes are not the only reason to fix it.

    `prior_covariance` is the FREE block, as `score_candidate` has always taken
    it; `lower`/`upper` are full-length (see `parameter_bounds`).
    """
    f_data = _precision(prior_covariance)
    f_prior = f_data + box_information(lower, upper, list(free_indices))
    # f_prior is positive definite by construction (box term), so this is an
    # inverse rather than a pseudo-inverse of a singular matrix.
    return f_prior, np.linalg.inv(f_prior)


def score_candidate(mech, candidate, *, free_estimate, prior_covariance,
                    free_indices, target_positions, sigma2, dt, bounds, table=None):
    """Score one candidate protocol against the current posterior.

    `table` is the design-bounds table (`rig.bounds_table`); when it carries response
    constraints the prediction is tested against them FIRST and a refused candidate
    returns without a Jacobian, which is both the cheap order and the honest one: a
    candidate the rig cannot measure has no information to rank.

    `free_estimate` is the full fitted vector (log10 constants + scale);
    `free_indices` are the positions NOT pinned; `prior_covariance` is the
    free-block covariance from the current fit; `target_positions` index into
    the free set (Ds targets).

    Takes the prior COVARIANCE, not its precision, on purpose. Passing the
    precision and re-inverting it to get the prior back does not round-trip
    when the matrix is near-singular -- which it always is here -- and the
    resulting prior determinant disagrees with the one a validation loop
    computes from the covariance directly. Two ways of writing the same
    quantity that disagree by decades is a bug that looks like a finding.

    `bounds` is (lower, upper) over the full vector (`parameter_bounds(mech)`)
    and is REQUIRED: the prior is `bayesian_prior`'s, fit curvature plus box,
    and a default that silently dropped the box would reintroduce the
    distance-from-unbounded gains it exists to remove.
    """
    _integrate, production = _int.compile_integrator(mech)
    n_k = mech.n_constants
    theta0 = _int.clean_surface(mech)

    y_np = rig.forcing(mech, candidate, dt)
    y = jnp.asarray(y_np)
    full = jnp.asarray(free_estimate)
    free_idx = jnp.asarray(free_indices)

    # A closed reverse constant is re-derived at the CANDIDATE's temperature.
    # This mirrors the module's existing simplification -- the fitted constants
    # are held while the candidate temperature scans -- so the gas tables move
    # with temperature and the implied adsorbate free energies do not. Both
    # halves of that statement are approximations of the same size, and a design
    # that moved one without the other would be inconsistent rather than better.
    cmap = None
    if mech.derived_names:
        from tcat_kinetics import thermo

        cmap = thermo.closure_map(
            mech, float(candidate["base_conditions"]["temperature_K"]))

    def predict(free_values):
        params = full.at[free_idx].set(free_values)
        if cmap is not None:
            k = cmap.extend_log10(params[:n_k])
        else:
            k = 10.0 ** params[:n_k]
        scale = 10.0 ** params[n_k]
        return scale * production(k, y, dt, theta0, "CO2")

    free_values = jnp.asarray(np.asarray(free_estimate)[free_indices])
    prediction = np.asarray(predict(free_values))
    resp = rig.response(table, candidate, y_np, prediction, mech.gas) if table else {}
    if resp and not resp["admissible"]:
        return DesignScore(candidate=candidate, log_det_v_post=float("inf"),
                           ds_log_det_v_targets=float("inf"), e_max_eig_v=float("inf"),
                           dir_ratio=float("nan"), ds_gain=0.0, response=resp)
    jacobian = np.asarray(jax.jacfwd(predict)(free_values))

    f_prior, v_prior = bayesian_prior(prior_covariance, *bounds, free_indices)
    f_candidate = jacobian.T @ jacobian / sigma2
    v_post = np.linalg.inv(f_prior + f_candidate)

    t = list(target_positions)
    ds_prior = _log_det(v_prior[np.ix_(t, t)])
    ds_post = _log_det(v_post[np.ix_(t, t)])

    sigma = float(np.sqrt(sigma2))
    dir_ratio = float(np.max(np.abs(prediction - prediction[-1])) / sigma)

    return DesignScore(
        candidate=candidate,
        log_det_v_post=_log_det(v_post),
        ds_log_det_v_targets=ds_post,
        e_max_eig_v=float(np.max(np.linalg.eigvalsh(v_post))),
        dir_ratio=dir_ratio,
        ds_gain=float(np.exp(ds_prior - ds_post)),
        predicted={"f_candidate_logdet": _log_det(f_candidate + 1e-300 * np.eye(len(t) and f_candidate.shape[0]))},
        response=resp,
    )


# ---------------------------------------------------------------- the grid


def candidate_grid(*, anchor_temperature_K, feed_o2, seed=1,
                   bounds=PROTOTYPE_BOUNDS):
    """Enumerate candidate PRBS protocols inside the prototype bounds.

    A grid, not an optimiser -- Yonge's choice too, for the same reasons: easy
    to parallelize, and it IS the baseline a cleverer search has to beat.
    Candidates violating the run-duration cap are pruned rather than silently
    truncated.

    The grid does not depend on the integrator step: a candidate is a PROTOCOL,
    and how finely it is later simulated is the scorer's business. This took a
    `dt` until 2026-09-03 that no caller passed and no line read.
    """
    temps = np.linspace(bounds["temperature_K"]["low"],
                        bounds["temperature_K"]["high"], 4)
    periods = [1.0, 2.0, 4.0, 8.0, 12.0]
    registers = [4, 5, 6, 7]
    highs = [0.015, 0.025, 0.035]

    out = []
    for temperature in temps:
        for period in periods:
            for register in registers:
                n_bits = 2 ** register - 1
                if period * n_bits > bounds["duration_s_max"]["value"]:
                    continue
                for high in highs:
                    out.append({
                        "protocol": "prbs",
                        "parameters": {
                            "species": "CO",
                            "low_mol_frac": 0.0,
                            "high_mol_frac": high,
                            "waveform": {
                                "form": "lfsr",
                                "register_length": register,
                                "taps": waveform.default_taps(register),
                                "seed": seed,
                                "bit_period_s": period,
                                "n_bits": n_bits,
                            },
                        },
                        "base_conditions": {
                            "temperature_K": float(temperature),
                            "pressure_kPa": 107.4,
                            "total_flow_sccm": 100.0,
                            "carrier": "He",
                            "feed_mol_frac": {"O2": feed_o2},
                        },
                    })
    return out
