"""Rank statistics for the PaveScan correlation test.

The question is not "is PaveScan's PCI numerically equal to the City's" -- the
City does not publish a number to compare against. It is "does PaveScan order
road blocks the way the City's own capital plan does": are blocks the City has
already resurfaced scored better than blocks it has scheduled but not yet done?

That is a discrimination question, so the primary statistic is AUC -- the
probability that a randomly chosen RENEWED block outscores a randomly chosen
SCHEDULED one. It is invariant to any monotonic rescaling of PCI, which matters
because PaveScan's deduct curve and the City's need not share a scale.

Two deliberate choices:

* Analysis runs at PROJECT level by default. Segments inside one project are not
  independent observations -- they are the same block of road cut into 100 m
  pieces -- and treating them as independent would inflate n and shrink the
  p-value for free.
* INV_PRIORITY is NOT used as a condition rank. Measured 2026-08-22, it holds
  only "1 - approved or allocated funding" and "2 - backup project", which
  encodes funding status, not pavement condition. Correlating against it would
  measure the City's budget queue.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

from src.validation.ground_truth import GroundTruthClass
from src.validation.matching import CONTROL

RENEWED = GroundTruthClass.RENEWED.value
SCHEDULED = GroundTruthClass.SCHEDULED.value

# Below this many blocks per class the test cannot separate signal from noise,
# and the honest answer is INCONCLUSIVE rather than a small-sample p-value.
MIN_PER_CLASS = 5

# At or below this AUC the ranking is not merely absent but backwards, which is
# the only situation that justifies the word FAIL. Mirrors the 0.60 WEAK band on
# the other side of chance, so the "indistinguishable from chance" zone is
# symmetric: 0.40 < AUC < 0.60.
#
# Set 2026-08-23, before any ground-truth pair existed, after the harness
# self-test surfaced the old rule reporting a coin flip as a failed control.
INVERTED_AUC = 0.40

# PRE-REGISTERED 2026-08-23, before any ground-truth pairs existed. Do not tune.
#
# The hazard this was written against has since SHRUNK, and the pin stays anyway.
# That is the point of a pre-registration: you do not unwind it because the risk
# it guarded turned out smaller, or the number it protects stops being a
# commitment and becomes a choice made with the answer already in view.
#
# Original hazard (legacy scorer, still reachable via --pci-method legacy):
# compute_pci_score summed a per-defect deduct with no density normalisation, so
# total deduct grew with defect COUNT and therefore with segment length. On the
# demo scan the same 385 defects walked from PCI 89 at 25 m to 37 at 300 m -- 52
# points, no data changed. The density scorer (default since 2026-08-23) derives
# deducts from distress DENSITY over fixed sample units and reads 85 "Good" at
# every length from 25 m to 500 m: spread 0.
#
# So under the default scorer the absolute-PCI hazard is gone. Two reasons the
# pin still earns its place:
#
#   1. Segment length still sets n. Across a 25-500 m sweep the segments per
#      class fell from 80 to 4, and AUC moved 0.139 -- mostly small-sample noise,
#      but 0.139 is wide enough to cross a verdict band (0.70 MODERATE vs 0.80
#      STRONG). That degree of freedom is scorer-independent.
#   2. --pci-method legacy is one flag away, and there the original 52-point
#      hazard is undiminished.
#
# AUC is invariant to monotone rescaling, so no scorer change can move a rank
# verdict on its own; this pin is about who chooses the knob and when, not about
# arithmetic. `correlate_scan.py --sensitivity` prints the sweep so the choice
# stays visible instead of buried in an argument default.
PROTOCOL_SEGMENT_LEN_M = 100.0

BOOTSTRAP_SEED = 20260822
BOOTSTRAP_ROUNDS = 5000

# Label-shuffling rounds for the negative control. 2000 gives a p-value
# resolution of ~0.0005, which is finer than any verdict band this test uses.
PERMUTATION_ROUNDS = 2000


@dataclass
class ComparisonResult:
    label: str
    n_pos: int
    n_neg: int
    auc: float | None
    ci: tuple[float, float] | None
    p_value: float | None
    median_pos: float | None
    median_neg: float | None
    spearman_rho: float | None = None
    spearman_p: float | None = None
    note: str = ""

    @property
    def n_pairs(self) -> int:
        """RENEWED x SCHEDULED comparisons the AUC is averaged over.

        This, not n_pos + n_neg, is the sample size that matters: AUC asks how
        often a renewed block outscores a scheduled one, and there are n_pos *
        n_neg such questions.
        """
        return self.n_pos * self.n_neg


@dataclass
class CorrelationReport:
    level: str
    counts: dict[str, int]
    primary: ComparisonResult
    positive_control_passed: bool | None
    verdict: str
    caveats: list[str] = field(default_factory=list)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 * P(tie), via the Mann-Whitney U identity."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = sps.mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (len(pos) * len(neg)))


def _bootstrap_auc_ci(
    pos: np.ndarray, neg: np.ndarray, rounds: int = BOOTSTRAP_ROUNDS
) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(rounds)
    for i in range(rounds):
        draws[i] = auc(
            rng.choice(pos, len(pos), replace=True),
            rng.choice(neg, len(neg), replace=True),
        )
    return (float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))


@dataclass
class PermutationResult:
    """What chance alone produces on this very data."""

    rounds: int
    n_pos: int
    n_neg: int
    observed_auc: float
    null_mean: float
    null_sd: float
    null_ci: tuple[float, float]
    p_value: float


def permutation_auc(
    pos: np.ndarray,
    neg: np.ndarray,
    rounds: int = PERMUTATION_ROUNDS,
    seed: int = BOOTSTRAP_SEED,
) -> PermutationResult:
    """Negative control: reshuffle the labels and see what chance scores.

    An AUC on its own is a claim. The first question a reviewer asks is "what
    would this look like if there were no signal at all?", and the honest way to
    answer is to destroy the signal in this exact sample -- same PCI values, same
    class sizes, labels shuffled -- and report the distribution that comes back.
    An observed AUC that sits inside its own null is not evidence, however
    comfortably it lands in a verdict band.

    This is a different question from the bootstrap CI, which asks how precisely
    a real effect is measured. Both ship because they fail in different ways: a
    tight CI around a null-indistinguishable AUC would still be worthless.

    Values are ranked ONCE outside the loop -- permuting labels cannot change the
    ranks of the pooled values, only which of them land in each class -- so the
    control costs a rank sort rather than `rounds` of Mann-Whitney.
    """
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("permutation needs at least one observation per class")

    observed = auc(pos, neg)
    ranks = sps.rankdata(np.concatenate([pos, neg]))
    offset = n_pos * (n_pos + 1) / 2.0
    denominator = float(n_pos * n_neg)

    rng = np.random.default_rng(seed)
    draws = np.empty(rounds)
    for i in range(rounds):
        drawn = rng.permutation(ranks)[:n_pos]
        draws[i] = (drawn.sum() - offset) / denominator

    # Add-one p-value: a permutation test can never justify p = 0, because the
    # observed labelling is itself one of the arrangements being counted.
    p_value = float((np.count_nonzero(draws >= observed) + 1) / (rounds + 1))
    return PermutationResult(
        rounds=rounds,
        n_pos=n_pos,
        n_neg=n_neg,
        observed_auc=observed,
        null_mean=float(draws.mean()),
        null_sd=float(draws.std(ddof=1)),
        null_ci=(float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))),
        p_value=p_value,
    )


def spearman(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """Rank correlation of PCI against the RENEWED(1) / SCHEDULED(0) label.

    On a two-class label this carries no information AUC does not already carry
    -- rho is a monotone function of it (the rank-biserial identity), so it can
    never disagree. It is computed and reported because it is the statistic the
    test switches to the moment the label stops being binary: if the City data
    request lands, `neg`/`pos` become a real ordinal condition score and rho
    becomes the primary number while AUC stops applying.

    Read it against the right ceiling. Half the ranks are tied by construction,
    so on a balanced binary label a PERFECT ranking scores rho = sqrt(3)*n /
    sqrt(4n^2 - 1), which tends to sqrt(3)/2 ~ 0.866 -- never 1.0. A rho of 0.85
    here is near-flawless agreement, not mediocre agreement, and reading it on
    the usual 0-1 scale would understate the result. AUC has no such ceiling,
    which is the other reason it stays primary.
    """
    values = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    result = sps.spearmanr(values, labels)
    return float(result.statistic), float(result.pvalue)


def compare(pos: np.ndarray, neg: np.ndarray, label: str) -> ComparisonResult:
    """Higher-is-better comparison: does `pos` outscore `neg`?"""
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    if len(pos) < MIN_PER_CLASS or len(neg) < MIN_PER_CLASS:
        return ComparisonResult(
            label=label,
            n_pos=len(pos),
            n_neg=len(neg),
            auc=None,
            ci=None,
            p_value=None,
            median_pos=float(np.median(pos)) if len(pos) else None,
            median_neg=float(np.median(neg)) if len(neg) else None,
            note=f"too few observations (need >= {MIN_PER_CLASS} per class)",
        )
    rho, rho_p = spearman(pos, neg)
    return ComparisonResult(
        label=label,
        n_pos=len(pos),
        n_neg=len(neg),
        auc=auc(pos, neg),
        ci=_bootstrap_auc_ci(pos, neg),
        p_value=float(sps.mannwhitneyu(pos, neg, alternative="greater").pvalue),
        median_pos=float(np.median(pos)),
        median_neg=float(np.median(neg)),
        spearman_rho=rho,
        spearman_p=rho_p,
    )


def aggregate_to_projects(labelled: pd.DataFrame) -> pd.DataFrame:
    """Collapse segments to one row per matched project (length-weighted PCI).

    CONTROL segments have no project, so each is kept as its own observation.
    """
    matched = labelled[labelled.project_id.notna()].copy()
    if not matched.empty:
        matched["w"] = (matched.end_m - matched.start_m).clip(lower=1e-9)
        grouped = (
            matched.groupby("project_id")
            .apply(
                lambda g: pd.Series(
                    {
                        "pci": np.average(g.pci, weights=g.w),
                        "gt_class": g.gt_class.iloc[0],
                        "n_segments": len(g),
                    }
                ),
                include_groups=False,
            )
            .reset_index()
        )
    else:
        grouped = pd.DataFrame(columns=["project_id", "pci", "gt_class", "n_segments"])

    controls = labelled[labelled.gt_class == CONTROL].copy()
    controls = controls.assign(project_id=None, n_segments=1)[
        ["project_id", "pci", "gt_class", "n_segments"]
    ]
    return pd.concat([grouped, controls], ignore_index=True)


def correlation_report(
    labelled: pd.DataFrame, level: str = "project"
) -> CorrelationReport:
    """Run the test and return a verdict that is allowed to say 'inconclusive'."""
    data = aggregate_to_projects(labelled) if level == "project" else labelled
    counts = {k: int(v) for k, v in data.gt_class.value_counts().items()}

    renewed = data.loc[data.gt_class == RENEWED, "pci"].to_numpy(dtype=float)
    scheduled = data.loc[data.gt_class == SCHEDULED, "pci"].to_numpy(dtype=float)
    primary = compare(renewed, scheduled, "RENEWED outscores SCHEDULED")

    caveats = [
        (
            "Ground truth is the City's capital plan, a proxy for condition, not "
            "a pavement survey. Blocks are also scheduled for budget, ward, and "
            "utility-coordination reasons unrelated to the surface."
        ),
        (
            "INV_PRIORITY encodes funding status, not condition, so it is not "
            "used as a condition rank."
        ),
        (
            "Spearman rho is reported alongside AUC but is not independent "
            "confirmation: against a two-class label the two are monotonically "
            "equivalent. It becomes the primary statistic only if the ground "
            "truth ever becomes an ordinal condition score."
        ),
    ]

    # Judged on the AUC, not on median_pos > median_neg. The medians tie on a
    # null result -- measured at 66.0 vs 66.0 on the _404a self-test -- and a
    # strict `>` read that tie as an inversion, so a coin flip was being reported
    # as "PaveScan is not tracking condition". A median also ignores the ranking
    # in the tails, which is the very thing the test is about.
    control_passed: bool | None = None
    if primary.auc is not None:
        control_passed = primary.auc > 0.5

    if primary.auc is None:
        verdict = (
            f"INCONCLUSIVE - {primary.note}. Counts: "
            f"RENEWED={primary.n_pos}, SCHEDULED={primary.n_neg}. "
            "Drive a route planned for coverage before drawing any conclusion."
        )
    elif primary.auc <= INVERTED_AUC:
        verdict = (
            f"FAIL - AUC {primary.auc:.2f}. Blocks the City already resurfaced "
            "scored WORSE than blocks it has scheduled. The ranking is not absent "
            "but inverted, so PaveScan is not tracking condition on this route."
        )
    elif primary.auc >= 0.80:
        verdict = (
            f"STRONG - AUC {primary.auc:.2f}, PaveScan ranks with the capital plan."
        )
    elif primary.auc >= 0.70:
        verdict = (
            f"MODERATE - AUC {primary.auc:.2f}, agreement present but not decisive."
        )
    elif primary.auc >= 0.60:
        verdict = f"WEAK - AUC {primary.auc:.2f}, only slightly better than chance."
    else:
        verdict = (
            f"NO AGREEMENT - AUC {primary.auc:.2f}, indistinguishable from chance. "
            "This is 'we measured no relationship', NOT 'we measured the opposite'."
        )

    return CorrelationReport(
        level=level,
        counts=counts,
        primary=primary,
        positive_control_passed=control_passed,
        verdict=verdict,
        caveats=caveats,
    )
