"""
The AlleleFractionEstimator: which alleles does the target carry at each candidate site?

A candidate site is a position with at least one candidate alt allele (an alt with at least
``--min-alt-bc`` reads in the mpileup VCF, at a position that is not a marker site). Each site
is estimated once, with one of two models:

- **LINKAGE** (SNP markers within ±window // 2): the reads at the site are assigned to their
  source strains using the markers, and the allele fractions are estimated from the bases of
  the reads assigned to the target (:mod:`cleansweep.linkage`). A prediction of 2+ alleles is
  then checked against the target's depth of coverage (the depth check).
- **DEPTH** (no SNP markers nearby): each candidate alt is decided from its allele depths
  (:mod:`cleansweep.depth_model`), unless most reads at the site map ambiguously.

The target's other variants are not known in advance, so the sites are estimated in two
passes (:meth:`AlleleFractionEstimator.estimate_two_passes`): the positions called in the first
pass are left out of the read likelihoods of the LINKAGE sites near them in the second.
"""

from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from cleansweep.depth_model import DepthModel, allele_fractions_without_markers
from cleansweep.linkage import (
    allele_fraction_posterior, base_counts, depth_check_alleles, predict_alleles,
    strain_log_likelihoods, strain_posteriors,
)
from cleansweep.markers import MarkerIndex, nearby_positions
from cleansweep.reads import ReadFilters, mean_mapping_quality, window_reads
from cleansweep.typing import File


@dataclass(frozen=True)
class EstimatorSettings:
    """
    Settings of the estimator's models (see the ``cleansweep filter`` options).

    Parameters
    ----------
    filters : ReadFilters
        The read rules (window, base quality, mapping quality, soft clips).
    unknown_divergence : float
        δ: per-site probability that the unknown strain differs from the reference. Defaults
        to 0.002.
    joint_em : bool
        Run the joint EM (with allele fractions at the candidate). Defaults to True.
    base_count_kind : {"hard", "soft"}
        How reads are assigned to the target when counting bases. Defaults to "hard".
    min_allele_reads : int
        Minimum reads for an allele to be predicted. Defaults to 2.
    min_allele_fraction : float
        Minimum allele fraction for an allele to be predicted. Defaults to 0.1.
    depth_check : bool
        Check predictions of 2+ alleles against the target's depth of coverage. Defaults to
        True.
    multiallelic_prior : float
        Prior probability of the multiallelic hypothesis in the depth check, 0 to 1. Defaults
        to 0.5.
    min_mean_mapping_quality : float
        DEPTH sites whose alignments have a lower mean mapping quality get no call (LowMQ).
        0 turns the check off. Defaults to 10.
    """

    filters: ReadFilters = field(default_factory=ReadFilters)
    unknown_divergence: float = 0.002
    joint_em: bool = True
    base_count_kind: Literal["hard", "soft"] = "hard"
    min_allele_reads: int = 2
    min_allele_fraction: float = 0.1
    depth_check: bool = True
    multiallelic_prior: float = 0.5
    min_mean_mapping_quality: float = 10

    def __post_init__(self):
        if not 0 <= self.multiallelic_prior <= 1:
            raise ValueError(f"multiallelic_prior must be between 0 and 1, got "
                             f"{self.multiallelic_prior}.")
        if self.base_count_kind not in ("hard", "soft"):
            raise ValueError(f"base_count_kind must be 'hard' or 'soft', got "
                             f"{self.base_count_kind}.")


@dataclass
class CandidateAllele:
    """
    A candidate alt allele of a site, with its filtered allele depths (used by DEPTH sites).

    Attributes
    ----------
    alt : str
        The alt allele.
    ref_depth, alt_depth : float
        Filtered reads with the ref and the alt allele (NaN if not counted).
    log_lik_target, log_lik_background : float
        Log-likelihoods of the depth model (NaN if not computed).
    """

    alt: str
    ref_depth: float = np.nan
    alt_depth: float = np.nan
    log_lik_target: float = np.nan
    log_lik_background: float = np.nan


@dataclass
class Site:
    """
    A candidate site to estimate.

    Attributes
    ----------
    contig : str
        Target contig.
    position : int
        1-based position.
    ref : str
        Reference allele.
    candidates : list of CandidateAllele
        The candidate alt alleles of the site.
    has_markers : bool
        Whether the site has SNP markers within ±window // 2 (LINKAGE) or not (DEPTH).
    """

    contig: str
    position: int
    ref: str
    candidates: List[CandidateAllele]
    has_markers: bool

    @property
    def method(self) -> str:
        """"LINKAGE" or "DEPTH"."""
        return "LINKAGE" if self.has_markers else "DEPTH"


@dataclass
class SiteEstimate:
    """
    The estimate at a site.

    Attributes
    ----------
    contig, position, ref, method
        As in :class:`Site`.
    status : str
        "ok"; "NoCall" (LINKAGE: no read left after the read filters; DEPTH: no candidate
        could be decided); or "LowMQ" (DEPTH: mean mapping quality too low).
    allele_fractions : pandas.DataFrame or None
        LINKAGE: the allele fractions after the depth check, indexed by base (see
        :func:`cleansweep.linkage.depth_check_alleles`). None otherwise.
    alt_estimates : dict
        DEPTH: each candidate alt's estimate (see
        :func:`cleansweep.depth_model.allele_fractions_without_markers`; None where the depths
        allow no decision).
    predicted : set of str or None
        The alleles the target carries (the reference allele included if carried). None if
        the site could not be decided.
    n_reads : int
        LINKAGE: reads left after the read filters (the reads the EM assigned).
    mean_mapping_quality : float
        DEPTH: mean mapping quality of the alignments at the site.
    excluded_positions : int
        LINKAGE: called positions in the window left out of the read likelihoods (pass 2).
    pass2 : bool
        Whether the site was re-estimated in pass 2.
    """

    contig: str
    position: int
    ref: str
    method: str
    status: str = "ok"
    allele_fractions: Optional[pd.DataFrame] = None
    alt_estimates: Dict[str, Optional[pd.DataFrame]] = field(default_factory=dict)
    predicted: Optional[Set[str]] = None
    n_reads: int = 0
    mean_mapping_quality: float = np.nan
    excluded_positions: int = 0
    pass2: bool = False

    @property
    def called_alts(self) -> Set[str]:
        """The predicted alleles other than the reference allele."""
        return set() if self.predicted is None else self.predicted - {self.ref}


@dataclass
class PassCounts:
    """
    Counts of the two-pass estimation.

    Attributes
    ----------
    pass1_sites, pass1_candidates : int
        Sites and candidate alleles estimated in pass 1.
    called_positions : int
        Positions where pass 1 predicts a non-reference allele.
    pass2_sites, pass2_candidates : int
        LINKAGE sites (and their candidate alleles) re-estimated in pass 2.
    changed_sites : int
        Sites re-estimated in pass 2 whose predicted alleles changed.
    pass1_seconds, pass2_seconds : float
        Time taken by each pass.
    """

    pass1_sites: int = 0
    pass1_candidates: int = 0
    called_positions: int = 0
    pass2_sites: int = 0
    pass2_candidates: int = 0
    changed_sites: int = 0
    pass1_seconds: float = 0.0
    pass2_seconds: float = 0.0


class AlleleFractionEstimator:
    """
    Estimate which alleles the target strain carries at candidate sites.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file with MD tags.
    markers : MarkerIndex
        The markers of the target's contigs.
    settings : EstimatorSettings
        Model settings.
    coverage_r, coverage_p : float, optional
        The NB of the target's depth of coverage (see
        :func:`cleansweep.coverage.fit_coverage`). Given together. Without them, the EM has no
        coverage term and the depth check does not apply.
    depth_model : DepthModel, optional
        The model of DEPTH sites. None gives every DEPTH site no call (NoCall), e.g. when the
        depth of background alleles cannot be estimated.
    target_prior : float, optional
        π of the depth model (see :func:`cleansweep.depth_model.fit_target_prior`). None gives
        every DEPTH site no call.
    """

    def __init__(
        self,
        bam_path: File,
        markers: MarkerIndex,
        settings: EstimatorSettings,
        coverage_r: Optional[float] = None,
        coverage_p: Optional[float] = None,
        depth_model: Optional[DepthModel] = None,
        target_prior: Optional[float] = None,
    ):
        if (coverage_r is None) != (coverage_p is None):
            raise ValueError("coverage_r and coverage_p must be given together, or both be "
                             "None.")
        self.bam_path = str(bam_path)
        self.markers = markers
        self.settings = settings
        self.coverage_r = coverage_r
        self.coverage_p = coverage_p
        self.depth_model = depth_model
        self.target_prior = target_prior

        # Positions left out of the read likelihoods, per contig (sorted). Set in pass 2
        self.excluded_positions: Dict[str, np.ndarray] = {}

    # --------------------------------------------------------------------------------------
    # One site
    # --------------------------------------------------------------------------------------

    def estimate(self, site: Site) -> SiteEstimate:
        """
        Estimate one site, in this process.

        Parameters
        ----------
        site : Site
            The site.

        Returns
        -------
        SiteEstimate
            The estimate.
        """
        return _estimate_site(self._task(site))

    def _task(self, site: Site) -> "_SiteTask":
        """
        Everything a worker process needs to estimate a site. The genome-wide marker table
        takes tens of MB, so a task carries only the site's nearby markers and nearby excluded
        positions.
        """
        half_window = self.settings.filters.half_window
        excluded = nearby_positions(
            self.excluded_positions.get(site.contig, np.zeros(0, dtype=np.int64)),
            site.position, half_window)
        return _SiteTask(
            bam_path=self.bam_path,
            site=site,
            settings=self.settings,
            nearby_markers=self.markers.nearby_snp_markers(site.contig, site.position)
            if site.has_markers else None,
            excluded_positions=excluded,
            coverage_r=self.coverage_r,
            coverage_p=self.coverage_p,
            depth_model_available=self.depth_model is not None
            and self.target_prior is not None,
            target_prior=self.target_prior,
        )

    # --------------------------------------------------------------------------------------
    # Many sites
    # --------------------------------------------------------------------------------------

    def estimate_many(self, sites: Sequence[Site], threads: int = 1) -> Iterator[SiteEstimate]:
        """
        Estimate several sites, up to ``threads`` at the same time.

        The sites are spread over worker processes rather than Python threads: estimating a
        site runs Python code that holds the global interpreter lock, so threads would mostly
        run one at a time. Each worker opens the BAM file itself.

        Parameters
        ----------
        sites : sequence of Site
            The sites.
        threads : int
            Worker processes. With 1, the sites are estimated one after the other in this
            process. Defaults to 1.

        Returns
        -------
        iterator of SiteEstimate
            The estimates, in the order of ``sites``, yielded as soon as they are ready.
        """
        from joblib import Parallel, delayed

        if threads < 1:
            raise ValueError(f"threads must be at least 1, got {threads}.")
        tasks = (delayed(_estimate_site)(self._task(site)) for site in sites)
        return Parallel(n_jobs=threads, return_as="generator")(tasks)

    def estimate_two_passes(
        self,
        sites: Sequence[Site],
        threads: int = 1,
        exclude_called: bool = True,
        progress: bool = False,
    ) -> Tuple[List[SiteEstimate], PassCounts]:
        """
        Estimate every site, leaving the target's likely variants out of the read likelihoods
        of the LINKAGE sites near them.

        The read likelihoods model the target as identical to its reference, so a target read
        that covers another variant of the target looks like a background read. The target's
        variants are not known in advance, so they come from the estimator's own calls:

        1. Pass 1: estimate every site, leaving out only the site itself.
        2. The called positions: those where pass 1 predicts a non-reference allele.
        3. Pass 2: re-estimate, leaving the called positions out, the LINKAGE sites with
           another called position within ±window // 2. DEPTH sites are decided from their
           depths, so pass 2 does not change them.

        Parameters
        ----------
        sites : sequence of Site
            Every candidate site.
        threads : int
            Worker processes (see :meth:`estimate_many`). Defaults to 1.
        exclude_called : bool
            Run pass 2. Defaults to True.
        progress : bool
            Show a progress bar. Defaults to False.

        Returns
        -------
        tuple
            The estimates (in the order of ``sites``) and the :class:`PassCounts`.
        """
        from time import time

        counts = PassCounts()
        original_excluded = self.excluded_positions

        # --- Pass 1: no other position left out ---
        t_start = time()
        self.excluded_positions = {}
        estimates = list(_progress(self.estimate_many(sites, threads), len(sites),
                                   "Estimating allele fractions (pass 1)", progress))
        counts.pass1_seconds = time() - t_start
        counts.pass1_sites = len(sites)
        counts.pass1_candidates = sum(len(site.candidates) for site in sites)

        if not exclude_called:
            self.excluded_positions = original_excluded
            return estimates, counts

        # --- The positions called in pass 1 ---
        called = {}
        for estimate in estimates:
            if estimate.called_alts:
                called.setdefault(estimate.contig, []).append(estimate.position)
        called = {contig: np.unique(np.asarray(positions, dtype=np.int64))
                  for contig, positions in called.items()}
        counts.called_positions = int(sum(len(positions) for positions in called.values()))

        # --- Pass 2: LINKAGE sites with another called position in the window ---
        t_start = time()
        self.excluded_positions = called
        half_window = self.settings.filters.half_window
        pass2_rows = [
            row for row, site in enumerate(sites)
            if site.has_markers and len(nearby_positions(
                called.get(site.contig, np.zeros(0, dtype=np.int64)), site.position,
                half_window)) > 0
        ]
        pass2_sites = [sites[row] for row in pass2_rows]
        pass2_estimates = _progress(self.estimate_many(pass2_sites, threads), len(pass2_sites),
                                    "Estimating allele fractions (pass 2)", progress)
        for row, estimate in zip(pass2_rows, pass2_estimates):
            before = estimates[row].predicted or set()
            counts.changed_sites += (estimate.predicted or set()) != before
            estimate.pass2 = True
            estimates[row] = estimate
        counts.pass2_seconds = time() - t_start
        counts.pass2_sites = len(pass2_rows)
        counts.pass2_candidates = sum(len(site.candidates) for site in pass2_sites)

        self.excluded_positions = original_excluded
        return estimates, counts


@dataclass
class _SiteTask:
    """What :func:`_estimate_site` needs to estimate one site (sent to a worker process)."""

    bam_path: str
    site: Site
    settings: EstimatorSettings
    nearby_markers: Optional[pd.DataFrame]
    excluded_positions: np.ndarray
    coverage_r: Optional[float]
    coverage_p: Optional[float]
    depth_model_available: bool
    target_prior: Optional[float]


def _estimate_site(task: _SiteTask) -> SiteEstimate:
    """Estimate one site (a module-level function, so worker processes can run it)."""
    if task.site.has_markers:
        return _estimate_linkage(task)
    return _estimate_depth(task)


def _estimate_linkage(task: _SiteTask) -> SiteEstimate:
    """
    Estimate a site with nearby markers (LINKAGE).

    A. The reads at the site and their bases in the window, after the read filters.
    B. The log-likelihood of each read under each source; the site itself and the nearby
       called positions (pass 2) are left out.
    C. The EM: each read's source, with the target's depth of coverage as a prior on its
       expected reads and, in the joint EM, the reads' bases at the site.
    D. The bases of the reads assigned to the target, their allele fractions, and the depth
       check.
    """
    site, settings = task.site, task.settings
    estimate = SiteEstimate(contig=site.contig, position=site.position, ref=site.ref,
                            method="LINKAGE", excluded_positions=len(task.excluded_positions))

    # A. Reads and their bases in the window
    pileups = window_reads(task.bam_path, site.contig, site.position, settings.filters)
    if pileups.empty:
        # No read left at the site (e.g., every read was filtered out)
        estimate.status = "NoCall"
        return estimate
    var_bases = pileups.xs(site.position, level="position")[["base", "quality"]]
    estimate.n_reads = len(var_bases)

    # B. Log-likelihood of each read under each source
    log_likelihoods = strain_log_likelihoods(
        task.nearby_markers, pileups, unknown_divergence=settings.unknown_divergence,
        exclude_positions=[site.position, *task.excluded_positions])

    # C. Each read's source
    posteriors, _ = strain_posteriors(
        log_likelihoods, coverage_r=task.coverage_r, coverage_p=task.coverage_p,
        var_bases=var_bases if settings.joint_em else None)

    # D. Bases of the target's reads, allele fractions and the depth check
    counts = base_counts(var_bases, posteriors, kind=settings.base_count_kind)
    allele_fractions = allele_fraction_posterior(counts, prior_alpha=1.0)
    if settings.depth_check:
        allele_fractions = depth_check_alleles(
            allele_fractions, task.coverage_r, task.coverage_p,
            multiallelic_prior=settings.multiallelic_prior,
            min_af=settings.min_allele_fraction, min_reads=settings.min_allele_reads)
    else:
        allele_fractions = allele_fractions.assign(
            assigned_count=allele_fractions["count"], p_multiallelic=np.nan, mlod=np.nan)

    estimate.allele_fractions = allele_fractions
    estimate.predicted = predict_alleles(allele_fractions, settings.min_allele_fraction,
                                         settings.min_allele_reads)
    return estimate


def _estimate_depth(task: _SiteTask) -> SiteEstimate:
    """
    Estimate a site without nearby markers (DEPTH).

    1. No call (LowMQ) if the mean mapping quality of the alignments at the site is below
       ``min_mean_mapping_quality`` (or no alignment covers it): the reads then map equally
       well elsewhere, e.g. in repeats, and the allele depths mix reads from other copies.
    2. Each candidate alt decides between its own ref and alt allele (see
       :func:`cleansweep.depth_model.allele_fractions_without_markers`).
    3. The target carries the alts whose mode is 1 and that have at least
       ``min_allele_reads`` reads; if there are none, it carries the reference allele. A site
       where no candidate could be decided gets no call (NoCall).
    """
    site, settings = task.site, task.settings
    estimate = SiteEstimate(contig=site.contig, position=site.position, ref=site.ref,
                            method="DEPTH")

    # 1. Mapping quality
    estimate.mean_mapping_quality = mean_mapping_quality(task.bam_path, site.contig,
                                                         site.position)
    if settings.min_mean_mapping_quality > 0 \
            and not estimate.mean_mapping_quality >= settings.min_mean_mapping_quality:
        estimate.status = "LowMQ"
        return estimate

    # 2. Each candidate alt. Without the depth model, no candidate can be decided
    for candidate in site.candidates:
        if not task.depth_model_available:
            estimate.alt_estimates[candidate.alt] = None
            continue
        estimate.alt_estimates[candidate.alt] = allele_fractions_without_markers(
            site.ref, candidate.alt, candidate.ref_depth, candidate.alt_depth,
            candidate.log_lik_target, candidate.log_lik_background, task.target_prior)

    # 3. The alleles the target carries
    decided = {alt: fractions for alt, fractions in estimate.alt_estimates.items()
               if fractions is not None}
    if not decided:
        estimate.status = "NoCall"
        return estimate
    carried = {alt for alt, fractions in decided.items()
               if fractions.loc[alt, "mode"] == 1
               and fractions.loc[alt, "count"] >= settings.min_allele_reads}
    estimate.predicted = carried if carried else {site.ref}
    return estimate


def _progress(iterable, total: int, description: str, show: bool):
    """Wrap an iterable in a tqdm progress bar if show is True."""
    if not show:
        return iterable
    from tqdm.auto import tqdm
    return tqdm(iterable, total=total, desc=description, unit="site", leave=False)
