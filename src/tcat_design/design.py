"""Model-based design of experiments over PRBS candidates, per fitted temperature.

The shape follows the group's own MBDoE paper (Yonge et al., IECR 2024) with the
corrections the registries record:

- Information matrices are BAYESIAN-AUGMENTED (F_prior + F_candidate), because
  the raw F on a sloppy fit is rank-deficient by many decades and an
  unaugmented determinant ties every candidate at -inf.
- Sensitivities are exact `jax.jacfwd` through the same differentiable forward
  model the fit used -- its solver and its time step, read from the fit -- not
  finite differences beside a Hessian, which was the paper's structural asymmetry.
- The free set is the FIT's: what it held (`pinned`) or its guard refused stays
  held at its value and is reported as held; nothing is pinned here. Where the
  fit's geometry names a flat direction made of two constants (one degree of
  freedom wearing two names), the design targets their IDENTIFIABLE combination
  (log10 K1 = log10 k1 - log10 k_1), never one member with the other pinned --
  a gain on one member conditional on pinning the other is the pin's, not the
  experiment's.
- Each candidate is scored against the run block of ITS OWN temperature: a
  per-temperature fit has no model of a rate constant at a temperature it did
  not fit, so candidates are enumerated only at fitted temperatures.
- Criteria are stated in the registry's sign convention: MINIMIZE scalars of
  the posterior covariance V = F^-1; the ranking reads each criterion's own GAIN
  per dimension (so blocks with different free sets compare).

Everything here is pure computation over things the fit already emits; the tool
wrapper in cli.py handles artifacts and provenance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from tcat_kinetics import integrate as _int
from tcat_kinetics import waveform
from tcat_kinetics.data import constant_bounds, fitted_scale_box

from .criteria import bayesian_prior, determined_basis, posterior_criteria
from . import rig

SCALE = "log10_scale"


# ---------------------------------------------------------------- the fit's posterior


def vector_name(name: str) -> str:
    """The fit vector's name for a constant: `k1` -> `log10_k1`; the scale unchanged.

    The fit's report names constants bare in `constants`, `pinned` and `geometry`
    and the vector `log10_<name>` in `free_parameters`; this is the one mapping."""
    name = str(name)
    return name if name.startswith("log10_") else f"log10_{name}"


def _display(name: str) -> str:
    return "scale" if name == SCALE else name.removeprefix("log10_")


def _combination_name(coefficients: dict) -> str:
    """`{log10_k1: 1, log10_k_1: -1}` -> `log10(k1/k_1)`."""
    out = ""
    for i, (name, c) in enumerate(coefficients.items()):
        base = _display(name)
        power = f"{abs(c):.3g}"          # the name shows 3 significant figures
        term = base if power == "1" else f"{base}^{power}"
        if i == 0:
            out = term if c > 0 else f"1/{term}"
        else:
            out += ("*" if c > 0 else "/") + term
    return f"log10({out})"


@dataclass
class PosteriorBlock:
    """One fitted temperature's posterior, as the design reads it from the report."""

    label: str
    temperature_K: float
    names: list                 # the full fitted vector: constants, then the scale
    estimate: np.ndarray
    covariance: np.ndarray      # full size, as the fit wrote it
    free: list                  # indices into `names`: the fit's free set
    held: list                  # [{"name", "value", "reason"}]
    combinations: list          # [{"name", "coefficients", "unresolved"}]
    coordinates: list           # [{"name", "kind", "row"}]: the designable coordinates
    targets: list               # indices into `coordinates`: the Ds targets
    sigma2: float
    geometry_source: str
    other_runs: list = field(default_factory=list)
    #: the run's `scale_policy` as the fit recorded it: where its scale box comes from
    scale_policy: dict = field(default_factory=dict)

    @property
    def free_covariance(self) -> np.ndarray:
        return self.covariance[np.ix_(self.free, self.free)]

    def target_rows(self) -> np.ndarray:
        return np.array([self.coordinates[t]["row"] for t in self.targets], dtype=float)

    def target_names(self) -> list:
        return [self.coordinates[t]["name"] for t in self.targets]

    def as_dict(self) -> dict:
        return {
            "run": self.label,
            "temperature_K": float(self.temperature_K),
            "other_runs_at_this_temperature": list(self.other_runs),
            "free": [self.names[i] for i in self.free],
            "held": list(self.held),
            "combinations": list(self.combinations),
            # kind: "combination" (the identifiable combination of a pair that is
            # one degree of freedom) or "parameter"
            "coordinates": [{"name": c["name"], "kind": c["kind"]} for c in self.coordinates],
            "ds_targets": self.target_names(),
            "residual_variance": float(self.sigma2),
            "free_set_from": self.geometry_source,
        }


def _flat_directions(geometry: dict) -> list:
    """The fit's flat directions as {vector name: loading}, duplicates removed."""
    out, seen = [], set()
    for direction in geometry.get("flat_directions") or []:
        mapped = {vector_name(k): float(v) for k, v in direction.items() if float(v) != 0.0}
        key = tuple(sorted((k, round(v, 6)) for k, v in mapped.items()))
        if mapped and key not in seen:
            seen.add(key)
            out.append(mapped)
    return out


#: Two free parameters whose fitted correlation reaches this are one degree of freedom
#: wearing two names (the same screen the former fix-and-design pinning used).
PAIR_CORRELATION = 0.95

#: A variance at or below this (sd 1e-6 decades) is the guard's zero: a precision no
#: fit of rate constants attains, left by roundoff where the guard wrote nothing.
ZERO_VARIANCE = 1e-12

#: A coordinate whose projection onto the fit's determined subspace is below this
#: fraction of its own length lies in a direction the fit HELD (`determined_basis`).
HELD_PROJECTION = 1e-6


def _identifiable_row(names: list, cov2: np.ndarray, loadings=None) -> tuple[dict, dict]:
    """(identifiable, unresolved) coefficient dicts for a pair, first coefficient 1.

    From the fit's flat-direction `loadings` when given (the identifiable combination
    is orthogonal to the flat direction), else from the pair's 2x2 covariance block
    (the identifiable combination is its smallest-variance eigenvector)."""
    a, b = names
    if loadings is not None:
        la, lb = loadings
        return {a: 1.0, b: -la / lb}, {a: 1.0, b: lb / la}
    _w, v = np.linalg.eigh(0.5 * (cov2 + cov2.T))
    small, large = v[:, 0], v[:, 1]
    return ({a: 1.0, b: float(small[1] / small[0])},
            {a: 1.0, b: float(large[1] / large[0])})


def _conditional_combinations(run: dict, names: list) -> dict:
    """{vector name: combination coefficients} for each constant the fit records as
    determined only through a held scale it did not identify, read from the run's
    `conditional_on` and `held_scale.scale_sensitivity` (d log10 k / d log10 scale):
    `{log10_k2: 1, log10_scale: -sensitivity}`, i.e. `log10(k2*scale)` when the
    sensitivity is -1. A constant conditional on anything but the scale, or without a
    recorded sensitivity, is refused by name rather than guessed."""
    marked = run.get("conditional_on") or {}
    if not marked:
        return {}
    sensitivity = dict(zip(run["constants"], (run.get("held_scale") or {}).get("scale_sensitivity", [])))
    out = {}
    for constant, on in marked.items():
        if [vector_name(h) for h in on] != [SCALE] or constant not in sensitivity:
            raise ValueError(
                f"run {run.get('label')}: conditional_on {constant!r}: {on!r} needs the fit's "
                "held_scale.scale_sensitivity for it, and only a held scale is supported")
        out[vector_name(constant)] = {vector_name(constant): 1.0,
                                      SCALE: -float(sensitivity[constant])}
    unknown = sorted(set(out) - set(names))
    if unknown:
        raise ValueError(f"run {run.get('label')}: conditional_on names {unknown}, which the "
                         f"fitted vector {names} does not carry")
    return out


def _projected(row: np.ndarray, basis: np.ndarray) -> float:
    """How much of a coordinate the fit determined: |row U| / |row|."""
    return float(np.linalg.norm(row @ basis) / max(np.linalg.norm(row), 1e-300))


def block_from_run(run: dict, *, target_fraction: float = 1 / 3) -> PosteriorBlock:
    """Read one run of a per-temperature fit report into a design block.

    The free set is the run's `geometry.free` (the fit's own determination);
    `pinned` and `geometry.refused_by_guard` are HELD, with the reason, at their
    values. A constant in `conditional_on` (determined only through a held scale the
    fit did not identify) stays free and is designed on as the combination it stands
    for, `log10(k2*scale)`, read from the fit's recorded sensitivity. A free parameter whose covariance row is not finite cannot enter a
    precision and is held too, saying so. A fit minted before geometry was recorded
    falls back to "every unpinned parameter with a finite positive variance", and
    the block records which source it used.

    A free parameter that lies entirely in a NULL direction of the fit's covariance
    (zero variance: its guard did not determine it) is held as well -- zero marginal
    variance is a hold, not knowledge -- and every other null direction is held by
    the prior itself (`criteria.determined_basis`).

    Coordinates: each pair of free parameters that is one degree of freedom -- a
    two-constant flat direction in the fit's geometry, or a fitted correlation of at
    least `PAIR_CORRELATION` -- becomes ONE coordinate, its identifiable combination
    (the partner along the ridge is reported as unresolved and is not a coordinate);
    every other free parameter is its own coordinate. Ds targets are the
    worst-determined `target_fraction` of the coordinates by their marginal sd under
    the fit's covariance (at least one).
    """
    constants = list(run["constants"])
    names = [vector_name(c) for c in constants] + [SCALE]
    estimate = np.r_[np.asarray(run["log10_k"], float), float(run["log10_scale"])]
    covariance = np.array(run.get("covariance"), dtype=float)
    if covariance.shape != (len(names), len(names)):
        raise ValueError(f"run {run.get('label')}: covariance is {covariance.shape}, the fitted "
                         f"vector has {len(names)} entries")
    index = {n: i for i, n in enumerate(names)}
    pinned = {vector_name(k): float(v) for k, v in (run.get("pinned") or {}).items()}
    # A constant the fit determined only through a held scale it did not identify
    # (`FitResult.conditional_on`) is, on this run, the COMBINATION the data fixes:
    # with the scale held, moving the constant is moving `k2 * scale^c`, where
    # c = -d(k2)/d(scale) is the fit's own sensitivity. It stays a coordinate --
    # holding it would drop a nuisance the candidate's information has to be shared
    # with, and credit the experiment with what the hold assumed -- and it is NAMED
    # as that combination, never as the bare constant.
    conditional = _conditional_combinations(run, names)
    geometry = run.get("geometry") or {}
    refused = {vector_name(n) for n in geometry.get("refused_by_guard") or []}

    if geometry.get("free"):
        free_names = [vector_name(n) for n in geometry["free"]]
        source = "the fit's geometry"
    else:
        diag = np.diag(covariance)
        free_names = [n for i, n in enumerate(names)
                      if n not in pinned and np.isfinite(diag[i]) and diag[i] > 0]
        source = "the covariance (the fit recorded no geometry)"
    unknown = sorted(set(free_names) - set(index))
    if unknown:
        raise ValueError(f"run {run.get('label')}: geometry names {unknown}, which the fitted "
                         f"vector {names} does not carry")

    held, free = [], []
    for i, name in enumerate(names):
        if name in pinned:
            held.append({"name": name, "value": pinned[name],
                         "reason": "held by the fit (pinned); not estimated here, so not designed"})
        elif name in refused:
            held.append({"name": name, "value": float(estimate[i]),
                         "reason": "refused by the fit's derivative guard; held at its value"})
        elif name not in free_names:
            held.append({"name": name, "value": float(estimate[i]),
                         "reason": f"not in the fit's free set ({source}); held at its value"})
        elif not np.isfinite(covariance[i]).all():
            held.append({"name": name, "value": float(estimate[i]),
                         "reason": "free in the fit, but its covariance row is not finite, so "
                                   "it cannot enter a precision; held at its value"})
        else:
            free.append(i)
    # A variance at or below ZERO_VARIANCE is the guard's zero, whatever roundoff left
    # in it: no rate constant is determined to a millionth of a decade.
    for i in free:
        if covariance[i, i] <= ZERO_VARIANCE:
            covariance[i, :] = 0.0
            covariance[:, i] = 0.0
    if free:
        basis, _f = determined_basis(covariance[np.ix_(free, free)])
        null = [i for p, i in enumerate(free)
                if _projected(np.eye(len(free))[p], basis) < HELD_PROJECTION]
        for i in null:
            held.append({"name": names[i], "value": float(estimate[i]),
                         "reason": "zero variance in the fit's covariance (a direction its guard "
                                   "did not determine): held at its value, as the fit's "
                                   "intervals are conditional on it"})
        free = [i for i in free if i not in null]
    if not free:
        raise ValueError(f"run {run.get('label')}: the fit held every parameter; nothing to design")
    held.sort(key=lambda h: index[h["name"]])
    position = {names[i]: p for p, i in enumerate(free)}
    cov_free = covariance[np.ix_(free, free)]
    basis, _f = determined_basis(cov_free)

    pairs = []                                   # (names, loadings or None)
    for direction in _flat_directions(geometry):
        if len(direction) == 2 and set(direction) <= set(position):
            pairs.append((list(direction), list(direction.values())))
    sd_all = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    free_names = [names[i] for i in free]
    correlated = []
    for x in range(len(free_names)):
        for y in range(x + 1, len(free_names)):
            i, j = index[free_names[x]], index[free_names[y]]
            if sd_all[i] > 0 and sd_all[j] > 0:
                r = covariance[i, j] / (sd_all[i] * sd_all[j])
                if abs(r) >= PAIR_CORRELATION:
                    correlated.append((-abs(r), x, y))
    for _r, x, y in sorted(correlated):
        pairs.append(([free_names[x], free_names[y]], None))

    combinations, paired, rows = [], set(), []
    for pair_names, loadings in pairs:
        if set(pair_names) & paired:
            continue
        i, j = index[pair_names[0]], index[pair_names[1]]
        identifiable, unresolved = _identifiable_row(
            pair_names, covariance[np.ix_([i, j], [i, j])], loadings)
        row = np.zeros(len(free))
        for n, c in identifiable.items():
            row[position[n]] = c
        name = _combination_name(identifiable)
        combinations.append({"name": name, "coefficients": identifiable,
                             "unresolved": _combination_name(unresolved),
                             "from": "the fit's flat direction" if loadings is not None
                                     else f"the fit's correlation (|r| >= {PAIR_CORRELATION})"})
        rows.append({"name": name, "kind": "combination", "row": row})
        paired |= set(pair_names)
    for i in free:
        if names[i] in paired:
            continue
        row = np.zeros(len(free))
        row[position[names[i]]] = 1.0
        if names[i] in conditional:
            coefficients = conditional[names[i]]
            name = _combination_name(coefficients)
            combinations.append({
                "name": name, "coefficients": coefficients,
                "unresolved": _combination_name({names[i]: 1.0, SCALE: -coefficients[SCALE]}),
                "from": "the fit's conditional_on: the scale is held at a value the fit did not "
                        "identify, so this run determines the constant only as this product"})
            rows.append({"name": name, "kind": "combination", "row": row})
            continue
        rows.append({"name": names[i], "kind": "parameter", "row": row})

    sd = [float(np.sqrt(max(r["row"] @ cov_free @ r["row"], 0.0))) for r in rows]
    # A coordinate the fit determined nothing of cannot be a target: its information
    # would be measured along a direction the prior holds.
    eligible = [k for k, r in enumerate(rows) if _projected(r["row"], basis) >= HELD_PROJECTION]
    if not eligible:
        raise ValueError(f"run {run.get('label')}: no coordinate of the free set lies in a "
                         "direction the fit determined; nothing a local design can target")
    n_targets = max(1, int(len(eligible) * target_fraction))
    order = sorted(eligible, key=lambda k: (-sd[k], k))
    targets = sorted(order[:n_targets])

    n_points = int(run["n_points"])
    sigma2 = float(run["residual_sum_of_squares"]) / max(n_points - len(free), 1)
    return PosteriorBlock(label=str(run["label"]), temperature_K=float(run["temperature_K"]),
                          names=names, estimate=estimate, covariance=covariance, free=free,
                          held=held, combinations=combinations, coordinates=rows,
                          targets=targets, sigma2=sigma2, geometry_source=source,
                          scale_policy=dict(run.get("scale_policy") or {}))


def posterior_blocks(report: dict) -> list:
    """One block per fitted temperature, coolest first.

    Where several runs share a temperature, the block is the run whose fit
    determined the most directions (`geometry.rank`), then the best R^2, then the
    first in the report; the others are named in the block. Combining two runs'
    separate fits into one posterior is not a step this tool takes silently."""
    by_temperature: dict = {}
    for order, run in enumerate(report["runs"]):
        by_temperature.setdefault(round(float(run["temperature_K"]), 2), []).append((order, run))
    blocks = []
    for _T, entries in sorted(by_temperature.items()):
        def merit(entry):
            order, run = entry
            rank = (run.get("geometry") or {}).get("rank") or 0
            return (-int(rank), -float(run.get("r_squared", 0.0)), order)
        chosen = sorted(entries, key=merit)
        block = block_from_run(chosen[0][1])
        block.other_runs = [str(run["label"]) for _o, run in chosen[1:]]
        blocks.append(block)
    return blocks


# ---------------------------------------------------------------- criteria


@dataclass
class DesignScore:
    candidate: dict
    log_det_v_post: float          # bayesian-d: minimize
    ds_log_det_v_targets: float    # ds over targets: minimize
    e_max_eig_v: float             # e: minimize
    dir_ratio: float               # triage: candidates with DIR << 1 are inert
    ds_gain: float                 # det(V_prior[t])/det(V_post[t]), >= 1
    #: Each criterion's own gain per dimension, what the ranking reads: Ds per target,
    #: D per free parameter, E as the ratio of largest prior to posterior eigenvalues.
    ds_gain_per_target: float = 0.0
    d_gain_per_parameter: float = 0.0
    e_gain: float = 0.0
    #: The run block the candidate was scored against (its own temperature's).
    block: str | None = None
    #: `rig.response`: the table's constraints read on the predicted trace. A candidate
    #: refused there never had its Jacobian computed and carries no gain.
    response: dict = field(default_factory=dict)


def parameter_bounds(mech, scale_policy=None):
    """(lower, upper) over the full fitted vector: the constants, then the scale.

    The same bounds the fitter enforced (`data.constant_bounds` from the
    specification; for the site-count scale, the box the fit RECORDED in the run's
    `scale_policy`, read by `fitted_scale_box`), so the box a design treats as prior
    knowledge is exactly the box the fit was refused outside -- not a second,
    drifting copy. The fitter centres the scale box on the record's physical value
    when the record states one; the fixed default box is the right one only for a
    record that states none (and for a report minted before the box was recorded).
    """
    kb = constant_bounds(mech)
    scale_lower, scale_upper = fitted_scale_box(scale_policy)
    lower = np.concatenate([kb[:, 0], [scale_lower]])
    upper = np.concatenate([kb[:, 1], [scale_upper]])
    return lower, upper


def score_candidate(mech, candidate, *, free_estimate, prior_covariance, free_indices,
                    sigma2, dt, bounds, target_positions=None, target_rows=None,
                    table=None, solver=_int.DEFAULT_SOLVER, observed="CO2", production=None,
                    block=None):
    """Score one candidate protocol against one temperature's posterior.

    `table` is the rig table (`rig.load_table`); when it carries response
    constraints the prediction is tested against them FIRST and a refused candidate
    returns without a Jacobian, which is both the cheap order and the honest one: a
    candidate the rig cannot measure has no information to rank.

    `free_estimate` is the full fitted vector (log10 constants + scale);
    `free_indices` are the positions the fit left free; `prior_covariance` is the
    free-block covariance from the fit. The Ds targets are either `target_rows`
    (linear combinations over the free set, e.g. log10 k1 - log10 k_1) or
    `target_positions` (indices into the free set).

    `solver`, `dt` and `observed` are the FIT's: the candidate is predicted by the
    forward model the posterior was estimated under. `production` may be passed
    pre-compiled (`tcat_kinetics.integrate.compile_integrator(mech, solver)[1]`) so a
    grid compiles once.

    Takes the prior COVARIANCE, not its precision, on purpose. Passing the
    precision and re-inverting it to get the prior back does not round-trip
    when the matrix is near-singular -- which it always is here -- and the
    resulting prior determinant disagrees with the one a validation loop
    computes from the covariance directly.

    `bounds` is (lower, upper) over the full vector (`parameter_bounds(mech)`)
    and is REQUIRED: the prior is `bayesian_prior`'s, fit curvature plus box,
    and a default that silently dropped the box would reintroduce the
    distance-from-unbounded gains it exists to remove.
    """
    if target_rows is None:
        if target_positions is None:
            raise TypeError("score_candidate needs target_rows or target_positions")
        target_rows = np.eye(len(free_indices))[list(target_positions)]
    target_rows = np.atleast_2d(np.asarray(target_rows, dtype=float))
    if observed not in mech.gas:
        raise ValueError(f"observed species {observed!r} is not a gas of {mech.spec_id} "
                         f"({list(mech.gas)})")
    if production is None:
        _integrate, production = _int.compile_integrator(mech, solver)
    n_k = mech.n_constants
    theta0 = _int.clean_surface(mech)

    y_np = rig.forcing(mech, candidate, dt)
    y = jnp.asarray(y_np)
    full = jnp.asarray(free_estimate)
    free_idx = jnp.asarray(free_indices)

    # A closed reverse constant is re-derived at the CANDIDATE's temperature, which
    # for a per-temperature block is the temperature the block was fitted at.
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
        return scale * production(k, y, dt, theta0, observed)

    free_values = jnp.asarray(np.asarray(free_estimate)[free_indices])
    prediction = np.asarray(predict(free_values))
    resp = rig.response(table, candidate, y_np, prediction, mech.gas) if table else {}
    if resp and not resp["admissible"]:
        return DesignScore(candidate=candidate, log_det_v_post=float("inf"),
                           ds_log_det_v_targets=float("inf"), e_max_eig_v=float("inf"),
                           dir_ratio=float("nan"), ds_gain=0.0, block=block, response=resp)
    jacobian = np.asarray(jax.jacfwd(predict)(free_values))

    f_prior, v_prior, basis = bayesian_prior(prior_covariance, *bounds, free_indices)
    j_sub = jacobian @ basis
    crit = posterior_criteria(f_prior, v_prior, j_sub.T @ j_sub / sigma2, target_rows @ basis)

    sigma = float(np.sqrt(sigma2))
    dir_ratio = float(np.max(np.abs(prediction - prediction[-1])) / sigma)
    return DesignScore(
        candidate=candidate,
        log_det_v_post=crit["log_det_v_post"],
        ds_log_det_v_targets=crit["ds_log_det_v_targets"],
        e_max_eig_v=crit["e_max_eig_v"],
        dir_ratio=dir_ratio,
        ds_gain=crit["ds_gain"],
        ds_gain_per_target=crit["ds_gain_per_target"],
        d_gain_per_parameter=crit["d_gain_per_parameter"],
        e_gain=crit["e_gain"],
        block=block,
        response=resp,
    )


def score_against_block(mech, candidate, block: PosteriorBlock, *, dt, bounds, table=None,
                        solver=_int.DEFAULT_SOLVER, observed="CO2", production=None):
    """`score_candidate` with everything read from one temperature's block."""
    return score_candidate(
        mech, candidate, free_estimate=block.estimate, prior_covariance=block.free_covariance,
        free_indices=block.free, target_rows=block.target_rows(), sigma2=block.sigma2, dt=dt,
        bounds=bounds, table=table, solver=solver, observed=observed, production=production,
        block=block.label)


# ---------------------------------------------------------------- the grid


def candidate_grid(*, bounds, seed=1, feed_mol_frac=None, temperatures_K=None):
    """Enumerate candidate PRBS protocols inside a BOX rig table.

    `bounds` is a validated table without `streams` (`rig.load_table`); every value
    here is read from it: the temperatures (`temperatures_K` when the caller gives
    them -- a per-temperature posterior gives its fitted ones -- else four across the
    table's temperature box), the bit periods and register lengths inside its
    ranges, the pulse's high levels (its `high_mol_frac.grid`, or three evenly
    spaced levels), and the pressure, total flow and steady co-feed of its
    `base_conditions`. `feed_mol_frac` replaces the co-feed for a contrast the
    caller asks for (a zero-oxygen dose).

    A grid, not an optimiser -- Yonge's choice too, for the same reasons: easy
    to parallelize, and it IS the baseline a cleverer search has to beat.
    Candidates violating the run-duration cap are pruned rather than silently
    truncated.

    The grid does not depend on the integrator step: a candidate is a PROTOCOL,
    and how finely it is later simulated is the scorer's business.
    """
    if "streams" in bounds:
        raise ValueError("candidate_grid enumerates a box table; a table with `streams` "
                         "is enumerated by rig.candidate_grid_streams")
    base = bounds["base_conditions"]
    feed = dict(base["feed_mol_frac"] if feed_mol_frac is None else feed_mol_frac)
    temps = (np.linspace(bounds["temperature_K"]["low"], bounds["temperature_K"]["high"], 4)
             if temperatures_K is None else [float(t) for t in temperatures_K])
    periods = rig._periods(bounds)
    registers = range(bounds["register_length"]["low"], bounds["register_length"]["high"] + 1)
    box = bounds["high_mol_frac"]
    highs = box.get("grid") or [float(h) for h in np.linspace(box["low"], box["high"], 3)]
    low = float(bounds["low_mol_frac"]["low"])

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
                            "low_mol_frac": low,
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
                            "pressure_kPa": base["pressure_kPa"],
                            "total_flow_sccm": base["total_flow_sccm"],
                            "carrier": rig.CARRIER,
                            "feed_mol_frac": dict(feed),
                        },
                    })
    return out
