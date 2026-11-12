"""
The target strain's depth of coverage.

The gaps (from ``cleansweep prepare``) are the regions of the target that no background
reference aligns to, so only the target's reads should map there. The depth of coverage at
the gaps therefore describes the target's depth: a negative binomial (NB) distribution is
fitted to it, robustly (see :func:`fit_coverage`). The NB is used by the read assignment at
candidates with markers, by the depth check, and by the model of candidates without markers.

The NB is parametrised as in ``scipy.stats.nbinom``: ``n`` (written r here) and ``p``, with
mean r (1 - p) / p and variance r (1 - p) / p².
"""

from dataclasses import dataclass, field
from time import time
from typing import Dict, Optional, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

from cleansweep.reads import ReadFilters, filtered_base_counts
from cleansweep.typing import File


@dataclass
class NegativeBinomialFit:
    """
    Result of :func:`fit_negative_binomial`.

    Attributes
    ----------
    r : float
        The ``n`` parameter of ``scipy.stats.nbinom``.
    p : float
        The ``p`` parameter of ``scipy.stats.nbinom``.
    converged : bool
        Whether the optimizer reported success.
    message : str
        The optimizer's message.
    """

    r: float
    p: float
    converged: bool = True
    message: str = ""


def fit_negative_binomial(
    depths: Sequence[int],
    lower: Optional[int] = None,
    upper: Optional[int] = None,
) -> NegativeBinomialFit:
    """
    Fit a negative binomial (NB) distribution to depths of coverage by maximum likelihood.

    The likelihood is maximized over (log r, logit p) with L-BFGS-B, which keeps r > 0 and
    0 < p < 1, starting from the method-of-moments estimates.

    With ``lower`` and ``upper``, the depths are those of a truncated NB: only the depths from
    lower to upper (both included) were kept. The likelihood of each depth is then its NB
    probability divided by the NB probability of a depth from lower to upper,

        P(k | lower ≤ k ≤ upper) = NB(k; r, p) / Σ_{j = lower..upper} NB(j; r, p),

    and the fitted NB is the distribution before the truncation, so leaving out the tails does
    not make it narrower.

    Parameters
    ----------
    depths : sequence of int
        Depths of coverage (non-negative integers). With lower and upper, every depth must be
        between them.
    lower : int, optional
        Smallest depth kept by the truncation. ``lower`` and ``upper`` are given together, or
        not at all (no truncation).
    upper : int, optional
        Largest depth kept by the truncation.

    Returns
    -------
    NegativeBinomialFit
        r and p, and whether the optimizer converged. A warning is raised if it did not.

    Raises
    ------
    ValueError
        If only one of lower and upper is given, or a depth is outside them.
    """
    from scipy.optimize import minimize
    from scipy.special import expit, gammaln, logsumexp

    # The log-likelihood only depends on how often each depth occurs, which makes it fast to
    # compute for millions of depths
    values, counts = np.unique(np.asarray(depths, dtype=int), return_counts=True)

    truncated = lower is not None or upper is not None
    if truncated:
        if lower is None or upper is None:
            raise ValueError("lower and upper must be given together, or both be None.")
        if values.min() < lower or values.max() > upper:
            raise ValueError("Every depth must be between lower and upper.")
        # Every depth a truncated NB can give
        support = np.arange(lower, upper + 1)

    def log_pmf(k: np.ndarray, r: float, p: float) -> np.ndarray:
        """log NB(k; r, p) = log Γ(k + r) - log Γ(r) - log k! + r log p + k log(1 - p)"""
        return gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * np.log(p) + k * np.log1p(-p)

    def negative_log_likelihood(params: np.ndarray) -> float:
        r, p = np.exp(params[0]), expit(params[1])
        log_likelihood = np.sum(counts * log_pmf(values, r, p))
        if truncated:
            # Each depth's probability is divided by the probability of a depth from lower to
            # upper
            log_likelihood -= counts.sum() * logsumexp(log_pmf(support, r, p))
        return -log_likelihood

    # Method of moments: mean = r (1 - p) / p and variance = mean / p. The NB needs a variance
    # larger than the mean, so the variance is kept at least 1% above it
    mean = np.average(values, weights=counts)
    variance = max(np.average((values - mean) ** 2, weights=counts), mean * 1.01)
    p_start = mean / variance
    r_start = mean * p_start / (1 - p_start)

    result = minimize(
        negative_log_likelihood,
        x0=[np.log(r_start), np.log(p_start / (1 - p_start))],
        method="L-BFGS-B",
    )
    if not result.success:
        warnings.warn(f"The negative binomial fit did not converge: {result.message}")

    return NegativeBinomialFit(r=float(np.exp(result.x[0])), p=float(expit(result.x[1])),
                               converged=bool(result.success), message=str(result.message))


@dataclass
class CoverageFit:
    """
    The target's depth of coverage, fitted by :func:`fit_coverage`.

    Attributes
    ----------
    r, p : float
        Parameters of the negative binomial (``scipy.stats.nbinom``'s n and p).
    n_sites : int
        Gap positions drawn.
    median : float
        Median filtered depth of the positions drawn.
    lower_depth, upper_depth : int
        Bounds of the central depths used in the fit (both included).
    n_central : int
        Positions with a central depth.
    converged : bool
        Whether the NB fit converged.
    message : str
        The optimizer's message.
    depths : numpy.ndarray
        Filtered depth of every position drawn (int).
    sites : pandas.DataFrame
        The positions drawn (columns ``contig``, ``position``).
    seconds : float
        Time taken.
    """

    r: float
    p: float
    n_sites: int
    median: float
    lower_depth: int
    upper_depth: int
    n_central: int
    converged: bool
    message: str
    depths: np.ndarray = field(repr=False)
    sites: pd.DataFrame = field(repr=False)
    seconds: float = 0.0

    @property
    def distribution(self):
        """The fitted NB, as a frozen ``scipy.stats.nbinom`` distribution."""
        return sps.nbinom(n=self.r, p=self.p)

    @property
    def mean(self) -> float:
        """Mean of the NB, r (1 - p) / p."""
        return self.r * (1 - self.p) / self.p

    @property
    def variance(self) -> float:
        """Variance of the NB, r (1 - p) / p²."""
        return self.r * (1 - self.p) / self.p ** 2

    def quantile(self, q: float) -> float:
        """Quantile q of the NB."""
        return float(self.distribution.ppf(q))


def gap_positions(gaps: pd.DataFrame, contigs: Dict[str, int]) -> pd.DataFrame:
    """
    Every position of the gaps, each once.

    Parameters
    ----------
    gaps : pandas.DataFrame
        Gaps, with columns ``contig``, ``start`` and ``end`` (1-based, both included). Ends
        beyond the contig are clipped to its length.
    contigs : dict of str to int
        Target contig names and lengths, in order.

    Returns
    -------
    pandas.DataFrame
        Columns ``contig`` and ``position``, sorted by contig (in the order of ``contigs``)
        and position. Contigs without gaps have no rows.
    """
    frames = []
    for contig, length in contigs.items():
        contig_gaps = gaps[gaps["contig"] == contig]
        if contig_gaps.empty:
            continue
        positions = np.unique(np.concatenate([
            np.arange(int(start), min(int(end), length) + 1)
            for start, end in zip(contig_gaps["start"], contig_gaps["end"])
        ]))
        positions = positions[positions >= 1]
        frames.append(pd.DataFrame({"contig": contig, "position": positions}))
    if not frames:
        return pd.DataFrame({"contig": pd.Series(dtype=str),
                             "position": pd.Series(dtype=np.int64)})
    return pd.concat(frames, ignore_index=True)


def draw_gap_sites(
    gaps: pd.DataFrame,
    contigs: Dict[str, int],
    n_sites: int,
    random_state: Optional[int] = None,
) -> pd.DataFrame:
    """
    Draw gap positions uniformly at random, without replacement.

    Every gap position of every contig is equally likely. With a single contig, this draws the
    same positions as the prototype script with the same seed:
    ``np.random.default_rng(seed).choice(positions, size, replace=False)``, sorted.

    Parameters
    ----------
    gaps : pandas.DataFrame
        Gaps (see :func:`gap_positions`).
    contigs : dict of str to int
        Target contig names and lengths, in order.
    n_sites : int
        Number of positions to draw. Every gap position is taken if there are fewer.
    random_state : int, optional
        Seed of the draw.

    Returns
    -------
    pandas.DataFrame
        Columns ``contig`` and ``position``, sorted by contig and position.
    """
    positions = gap_positions(gaps, contigs)
    rng = np.random.default_rng(random_state)
    # Choosing indices draws the same elements as choosing from the positions themselves
    drawn = rng.choice(len(positions), size=min(n_sites, len(positions)), replace=False)
    # The positions are sorted by contig and position, so sorting the indices sorts the draw
    return positions.iloc[np.sort(drawn)].reset_index(drop=True)


def fit_coverage(
    bam_path: File,
    gaps: pd.DataFrame,
    contigs: Dict[str, int],
    filters: ReadFilters,
    n_sites: int = 10_000,
    lower: float = 0.5,
    upper: float = 1.5,
    random_state: Optional[int] = None,
    threads: int = 1,
) -> CoverageFit:
    """
    Fit the negative binomial (NB) distribution of the target's depth of coverage, robustly,
    from the depths at the gaps.

    Background strains without a reference can map to the gaps too, which inflates the depth
    of whole gaps or of positions within them. Fitting every gap depth gave r ≈ 1–2 in 100x
    benchmark samples, which is useless, so the fit only uses the central depths:

    1. Positions: ``n_sites`` positions drawn at random from all gap positions (see
       :func:`draw_gap_sites`).
    2. Depths: the filtered depth at each position (the reads the estimator would use, see
       :func:`cleansweep.reads.filtered_base_counts`). Positions without reads have depth 0.
    3. Central depths: from ceil(lower × m) to floor(upper × m), where m is the median depth
       of the positions drawn. The median is the target's typical depth as long as fewer than
       half of the positions have an inflated (or deflated) depth.
    4. Fit: a truncated NB, fitted to the central depths (see :func:`fit_negative_binomial`),
       so leaving out the tails does not make it narrower than the target's distribution.

    One NB is fitted over all target contigs.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    gaps : pandas.DataFrame
        Gaps, with columns ``contig``, ``start`` and ``end`` (1-based, both included).
    contigs : dict of str to int
        Target contig names and lengths, in order.
    filters : ReadFilters
        The read rules.
    n_sites : int
        Gap positions drawn. Defaults to 10,000.
    lower : float
        Lower bound of the central depths, as a multiple of the median. Defaults to 0.5.
    upper : float
        Upper bound of the central depths, as a multiple of the median. Defaults to 1.5.
    random_state : int, optional
        Seed of the random draw of positions.
    threads : int
        Worker processes counting the depths. Defaults to 1.

    Returns
    -------
    CoverageFit
        The NB and the details of the fit.

    Raises
    ------
    ValueError
        If ``lower`` and ``upper`` are not 0 ≤ lower < upper, if there are no gaps, or if the
        median depth at the gaps is 0.
    """
    if not 0 <= lower < upper:
        raise ValueError(f"lower and upper must satisfy 0 <= lower < upper, got {lower} and "
                         f"{upper}.")

    t_start = time()

    # 1. Positions drawn from the gaps
    sites = draw_gap_sites(gaps, contigs, n_sites, random_state)
    if sites.empty:
        raise ValueError(
            "The target has no gaps (regions that no background reference aligns to), so its "
            "depth of coverage cannot be fitted. The backgrounds cover the whole target; "
            "check the background references, or lower --min-identity / raise --min-length "
            "in cleansweep prepare.")

    # 2. The filtered depth at each position
    depths = filtered_base_counts(bam_path, sites, filters, threads=threads) \
        .sum(axis=1).to_numpy()

    # 3. The central depths
    median = float(np.median(depths))
    if median <= 0:
        raise ValueError(
            "The median depth at the gaps (regions of the target that no background reference "
            "aligns to) is 0, so the target's depth of coverage cannot be fitted. Is the target "
            "strain in this sample, and were its reads aligned to the reference of cleansweep "
            "prepare?")
    lower_depth = int(np.ceil(lower * median))
    upper_depth = int(np.floor(upper * median))
    central_depths = depths[(depths >= lower_depth) & (depths <= upper_depth)]

    # 4. The truncated NB fit
    fit = fit_negative_binomial(central_depths, lower=lower_depth, upper=upper_depth)

    return CoverageFit(
        r=fit.r, p=fit.p, n_sites=len(sites), median=median, lower_depth=lower_depth,
        upper_depth=upper_depth, n_central=len(central_depths), converged=fit.converged,
        message=fit.message, depths=depths.astype(np.int64), sites=sites,
        seconds=time() - t_start,
    )
