"""
The ``.csp`` file: a summary of a ``cleansweep filter`` run.

``cleansweep filter`` writes ``cleansweep.filter.csp``, a :class:`FilterSummary` saved with
joblib (compressed). It holds plain data only (numbers, strings, small arrays and DataFrames):
the provenance of the run, the fitted models, counts and timings. ``cleansweep inspect`` reads
it. It replaces the ``cleansweep.filter.swp`` and ``cleansweep.posterior.swp`` files of
CleanSweep ≤ 1.0.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from cleansweep.typing import File

#: Version of the .csp format written by this version of CleanSweep.
CSP_FORMAT_VERSION = 1


@dataclass
class CoverageSummary:
    """
    The target's depth of coverage (see :func:`cleansweep.coverage.fit_coverage`).

    Attributes
    ----------
    r, p : float
        Negative binomial parameters (``scipy.stats.nbinom``'s n and p).
    mean, variance : float
        Mean and variance of the NB.
    q025, q975 : float
        2.5% and 97.5% quantiles of the NB.
    median : float
        Median filtered depth of the gap positions drawn.
    lower_depth, upper_depth : int
        Bounds of the central depths used in the fit.
    n_sites : int
        Gap positions drawn.
    n_central : int
        Positions with a central depth.
    converged : bool
        Whether the fit converged.
    message : str
        The optimizer's message.
    depths : numpy.ndarray
        Filtered depth of each gap position drawn.
    """

    r: float
    p: float
    mean: float
    variance: float
    q025: float
    q975: float
    median: float
    lower_depth: int
    upper_depth: int
    n_sites: int
    n_central: int
    converged: bool
    message: str
    depths: np.ndarray = field(repr=False)


@dataclass
class BackgroundSummary:
    """
    The depth of background alleles (the KDE of the model of candidates without markers).

    Attributes
    ----------
    sites : pandas.DataFrame
        The background sites (marker sites), with columns ``contig``, ``position``,
        ``alt_allele`` and ``alt_depth`` (filtered alt depth).
    n_sites : int
        Number of background sites (positions).
    bandwidth : float or None
        KDE bandwidth (standard deviation of the kernel, in reads). None if no KDE was fitted.
    used : bool
        Whether the KDE was used. False when prepare had no background references (the
        depth-only model leaves the KDE out) or the KDE could not be fitted.
    """

    sites: pd.DataFrame
    n_sites: int
    bandwidth: Optional[float]
    used: bool


@dataclass
class DepthModelSummary:
    """
    The model of candidates without markers.

    Attributes
    ----------
    mode : str
        "kde" (NB and background KDE), "target_only" (prepare without background references:
        NB only) or "unavailable" (the KDE could not be fitted: no call).
    prior : float or None
        π, the prior probability that a candidate without markers is a variant of the target.
        None if not estimated.
    n_candidates : int
        Candidate alleles without markers.
    n_used : int
        Candidates used to estimate π (with a finite log-likelihood).
    converged : bool or None
        Whether the EM for π converged.
    n_iterations : int or None
        EM iterations.
    depth_cutoff : float
        NB.ppf(depth_cutoff_quantile): a hypothesis giving the target fewer reads is ruled
        out.
    """

    mode: str
    prior: Optional[float]
    n_candidates: int
    n_used: int
    converged: Optional[bool]
    n_iterations: Optional[int]
    depth_cutoff: float


@dataclass
class FilterSummary:
    """
    Summary of a ``cleansweep filter`` run.

    Attributes
    ----------
    format_version : int
        Version of the .csp format.
    version : str
        CleanSweep version.
    command : str
        The command line.
    date : str
        Date and time of the run (ISO 8601).
    sample_name : str
        Sample name written to the VCF.
    inputs : dict
        Paths of the BAM file, the reference FASTA and the prepare file, and the prepare
        format version.
    parameters : dict
        Every parameter value of the run.
    contigs : pandas.DataFrame
        One row per target contig (indexed by name) with columns ``length``, ``gap_length``,
        ``marker_sites`` and ``snp_markers``.
    coverage : CoverageSummary
        The target's depth of coverage.
    background : BackgroundSummary
        The depth of background alleles.
    depth_model : DepthModelSummary
        The model of candidates without markers.
    counts : dict
        Counts of the run (alleles, candidates, sites per method, VCF lines and calls per
        FILTER, multiallelic sites, depth check, two passes, LowRefBC sites).
    timings : dict
        Seconds taken by each step.
    warnings : list of str
        Warnings raised during the run.
    """

    version: str
    command: str
    date: str
    sample_name: str
    inputs: Dict[str, object]
    parameters: Dict[str, object]
    contigs: pd.DataFrame
    coverage: CoverageSummary
    background: BackgroundSummary
    depth_model: DepthModelSummary
    counts: Dict[str, object] = field(default_factory=dict)
    timings: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    format_version: int = CSP_FORMAT_VERSION


def save_summary(summary: FilterSummary, path: File) -> None:
    """
    Write a :class:`FilterSummary` to a .csp file.

    Parameters
    ----------
    summary : FilterSummary
        The summary.
    path : str or Path
        Output path (``cleansweep.filter.csp``).
    """
    joblib.dump(summary, path, compress=3)


def load_summary(path: File) -> FilterSummary:
    """
    Read a .csp file written by ``cleansweep filter``.

    Parameters
    ----------
    path : str or Path
        The .csp file.

    Returns
    -------
    FilterSummary
        The summary.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not a .csp file (e.g., a ``cleansweep.filter.swp`` file of CleanSweep
        ≤ 1.0), or has an unknown format version.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist.")
    try:
        content = joblib.load(path)
    except Exception as error:   # e.g., classes of CleanSweep 1.0 that no longer exist
        raise ValueError(
            f"{path} is not a CleanSweep 2 summary (.csp) file. Summaries of CleanSweep ≤ 1.0 "
            "(cleansweep.filter.swp) cannot be read by this version; re-run cleansweep filter. "
            f"({type(error).__name__}: {error})") from error
    if not isinstance(content, FilterSummary):
        raise ValueError(
            f"{path} is not a CleanSweep 2 summary (.csp) file (it holds a "
            f"{type(content).__name__}). Summaries of CleanSweep ≤ 1.0 (cleansweep.filter.swp) "
            "cannot be read by this version; re-run cleansweep filter.")
    if content.format_version != CSP_FORMAT_VERSION:
        raise ValueError(f"{path} has .csp format version {content.format_version}, but this "
                         f"version of CleanSweep reads version {CSP_FORMAT_VERSION}.")
    return content
