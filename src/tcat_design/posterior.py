"""The posterior a design consumes, read from a fit's REPORT and nothing else.

Until 2026-10-08 the CLI imported `tcat_fit.joint.JointFitResult` for this shape, which put
the whole fitter in the design tool's identity: every tcat-fit change re-hashed every design
(tcat-fit#14, a fix to a path no design takes, moved the id of each published metals design).
A fit artifact's `report.json` already carries everything a criterion reads, so the design
reads the report. This is the `Posterior` the Stage 2 debt note asked for; it lives here
rather than in the kinetics library because the report is the contract between the two
tools, and the kinetics library does not know what a report is.

One thing the old path dropped: the report's `geometry` (the fit's own free set,
`solution_geometry`) was never handed to the criterion, so `score_candidates` always fell
back to covariance invertibility and said so in every log. It is carried now.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Posterior:
    theta: np.ndarray
    covariance: np.ndarray
    names: tuple[str, ...]
    rss: float
    n_points: int
    per_run_r2: list[float] = field(default_factory=list)
    #: `solution_geometry` as the fit recorded it (free / held names), or None for a
    #: fit minted before geometry was recorded.
    geometry: dict | None = None

    @classmethod
    def from_report(cls, report: dict) -> "Posterior":
        return cls(
            theta=np.asarray(report["theta"], dtype=float),
            covariance=np.asarray(report["covariance"], dtype=float),
            names=tuple(report["parameters"]),
            rss=float(report["rss"]),
            n_points=int(report["n_points"]),
            per_run_r2=list(report.get("per_run_r_squared", [])),
            geometry=report.get("geometry"),
        )
