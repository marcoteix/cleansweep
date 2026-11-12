"""
``cleansweep filter``: call the target strain's variants from a BAM file.

The pipeline (:class:`CleanSweepFilter`):

1. Load the prepare outputs (markers, gaps, contigs) and check the BAM file.
2. Pile up the reads with bcftools mpileup, and read the alt alleles with at least
   ``min_alt_bc`` reads. Alleles at marker sites are attributed to background strains; the
   others are candidates.
3. Fit the target's depth of coverage at the gaps (a negative binomial, NB).
4. Find which candidates have SNP markers within the window (LINKAGE) and which do not
   (DEPTH).
5. Count the filtered allele depths (the reads the estimator would use) at the DEPTH
   candidates and at a sample of marker sites (the background sites).
6. Fit the depth of background alleles (a KDE of the alt depths at the background sites) and
   the prior π of the DEPTH model.
7. Estimate every candidate site, in two passes (see
   :meth:`cleansweep.estimator.AlleleFractionEstimator.estimate_two_passes`).
8. Decide the calls, FILTER and GT of each line, with the LowRefBC override (see
   :func:`call_site`).
9. Write the VCF and the summary (.csp).
"""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
import logging
from pathlib import Path
import sys
from time import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from cleansweep.__version__ import __version__
from cleansweep.coverage import CoverageFit, fit_coverage
from cleansweep.depth_model import DepthModel, fit_background_kde, fit_target_prior
from cleansweep.estimator import (
    AlleleFractionEstimator, CandidateAllele, EstimatorSettings, PassCounts, Site,
    SiteEstimate,
)
from cleansweep.markers import MarkerIndex, background_sites
from cleansweep.mpileup import read_mpileup_alleles, run_mpileup
from cleansweep.prepare_data import PrepareData, load_prepare
from cleansweep.reads import (
    COUNT_COLUMNS, ReadFilters, bam_sample_name, check_bam, filtered_base_counts,
)
from cleansweep.summary import (
    BackgroundSummary, CoverageSummary, DepthModelSummary, FilterSummary, save_summary,
)
from cleansweep.typing import Directory, File
from cleansweep.vcf import (
    BASES, OutputLine, SiteOutput, WriterSettings, write_variants_vcf,
)

#: File names written by ``cleansweep filter`` in its output directory.
VCF_NAME = "cleansweep.variants.vcf.gz"
SUMMARY_NAME = "cleansweep.filter.csp"
LOG_NAME = "cleansweep.filter.log"
MPILEUP_NAME = "cleansweep.mpileup.vcf.gz"


@dataclass
class FilterParameters:
    """
    Parameters of ``cleansweep filter`` (see the CLI help and the method page of the
    documentation).

    Attributes
    ----------
    min_alt_bc : int
        Alt alleles with at least this many reads in the mpileup VCF are evaluated.
        Defaults to 10.
    min_ref_bc : int
        At a site with fewer reads with the reference allele, the target is taken not to
        carry it (LowRefBC). Defaults to 20.
    min_depth : int
        Positions with a lower total depth get no call (LowCov). Defaults to 10.
    min_base_quality : int
        Minimum base quality (Phred), for bcftools mpileup and the estimator. Defaults to 13.
    window : int
        Full width of the window around a site, in bp. Defaults to 1000.
    min_mapping_quality : int
        Reads with an alignment of lower mapping quality in the window are not used.
        Defaults to 1.
    max_soft_clipped : int or None
        Reads with more soft-clipped bases in the window are not used; None turns the check
        off. Defaults to 0.
    unknown_divergence : float
        δ of the unknown strain. Defaults to 0.002.
    joint_em : bool
        Joint EM with allele fractions at the site. Defaults to True.
    base_count_kind : str
        "hard" or "soft" assignment of reads to the target. Defaults to "hard".
    min_allele_reads : int
        Minimum reads of a predicted allele. Defaults to 2.
    min_af : float
        Minimum allele fraction of a predicted allele. Defaults to 0.1.
    exclude_called_variants : bool
        Estimate in two passes. Defaults to True.
    depth_check : bool
        Check predictions of 2+ alleles against the target's depth. Defaults to True.
    multiallelic_prior : float
        Prior of the multiallelic hypothesis in the depth check. Defaults to 0.5.
    n_coverage_sites : int
        Gap positions drawn to fit the target's depth of coverage. Defaults to 10,000.
    coverage_lower, coverage_upper : float
        Bounds of the central depths, as multiples of the median. Defaults to 0.5 and 1.5.
    background_sites : int
        Marker sites whose alt depths give the depth of background alleles (0: all).
        Defaults to 2000.
    depth_cutoff_quantile : float
        DEPTH model: quantile of the NB below which a hypothesis is ruled out. Defaults to 0.1.
    min_mean_mapping_quality : float
        DEPTH sites with a lower mean mapping quality get no call (LowMQ). Defaults to 10.
    seed : int
        Random seed (gap positions and background sites). Defaults to 23.
    threads : int
        Worker processes. Defaults to 1.
    count_batch_size : int
        Positions counted together when counting filtered depths. Defaults to 256.
    max_chunk_span : int
        Largest span of a chunk of positions counted together, in bp. Defaults to 5000.
    background_block_size : int
        Size of the blocks in which background sites are drawn, in bp. Defaults to 5000.
    """

    min_alt_bc: int = 10
    min_ref_bc: int = 20
    min_depth: int = 10
    min_base_quality: int = 13
    window: int = 1000
    min_mapping_quality: int = 1
    max_soft_clipped: Optional[int] = 0
    unknown_divergence: float = 0.002
    joint_em: bool = True
    base_count_kind: str = "hard"
    min_allele_reads: int = 2
    min_af: float = 0.1
    exclude_called_variants: bool = True
    depth_check: bool = True
    multiallelic_prior: float = 0.5
    n_coverage_sites: int = 10_000
    coverage_lower: float = 0.5
    coverage_upper: float = 1.5
    background_sites: int = 2000
    depth_cutoff_quantile: float = 0.1
    min_mean_mapping_quality: float = 10
    seed: int = 23
    threads: int = 1
    count_batch_size: int = 256
    max_chunk_span: int = 5000
    background_block_size: int = 5000

    def read_filters(self) -> ReadFilters:
        """The read rules."""
        return ReadFilters(window=self.window, min_base_quality=self.min_base_quality,
                           min_mapping_quality=self.min_mapping_quality,
                           max_soft_clipped=self.max_soft_clipped)

    def estimator_settings(self) -> EstimatorSettings:
        """The estimator's settings."""
        return EstimatorSettings(
            filters=self.read_filters(), unknown_divergence=self.unknown_divergence,
            joint_em=self.joint_em, base_count_kind=self.base_count_kind,
            min_allele_reads=self.min_allele_reads, min_allele_fraction=self.min_af,
            depth_check=self.depth_check, multiallelic_prior=self.multiallelic_prior,
            min_mean_mapping_quality=self.min_mean_mapping_quality)


# ------------------------------------------------------------------------------------------
# Calls, FILTER and GT at a site
# ------------------------------------------------------------------------------------------

@dataclass
class SiteCall:
    """
    The calls at a site (see :func:`call_site`).

    Attributes
    ----------
    lines : list of (str, str, str)
        (alt, FILTER, GT) of each line, in A, C, G, T order.
    carried : set of str or None
        The alleles the target carries (TA). None if unknown (no call).
    low_ref_bc : bool
        Whether the LowRefBC override applied.
    top_alt_called : bool
        Whether the override called the top alt because nothing else was called.
    """

    lines: List[Tuple[str, str, str]]
    carried: Optional[Set[str]]
    low_ref_bc: bool = False
    top_alt_called: bool = False


def _base_order(allele: str) -> Tuple[int, str]:
    """Sort key: A, C, G, T first, in that order, then any other allele."""
    return (BASES.index(allele) if allele in BASES else len(BASES), allele)


def top_alt(alt_depths: Dict[str, int]) -> str:
    """
    The alt allele with the most total reads; ties are broken in A, C, G, T order.

    Parameters
    ----------
    alt_depths : dict of str to int
        Total reads of each alt allele.

    Returns
    -------
    str
        The top alt.
    """
    return min(alt_depths, key=lambda alt: (-alt_depths[alt], _base_order(alt)))


def call_site(
    method: str,
    ref: str,
    alt_depths: Dict[str, int],
    depth: int,
    ref_depth: int,
    estimate: Optional[SiteEstimate],
    min_depth: int,
    min_ref_bc: int,
) -> SiteCall:
    """
    The lines, FILTER and GT of a site with candidate or marker-site alt alleles.

    The target carries:

    - at LINKAGE sites, the alleles predicted after the depth check;
    - at DEPTH sites, the alts whose depths say so, or else the reference allele;
    - at MARKER sites (marker sites, not estimated), the reference allele.

    FILTER values are assigned in this order:

    1. LowCov (GT "."): total depth below ``min_depth``.
    2. LowRefBC (GT 1): fewer than ``min_ref_bc`` reads with the reference allele. The target
       is taken not to carry it: the alleles called are the predicted alleles minus the
       reference allele, or, if that leaves none (including a site without an estimate, and
       a marker site), the top alt (:func:`top_alt`). The other alt lines keep their usual
       FILTER and get GT 0, because the override decides the site. Otherwise, PASS (GT 1):
       the target carries the alt.
    3. RefVar (GT 0): marker site.
    4. LowAltBC (GT 0): given by the VCF writer to positions without candidate alleles.
    5. LowMQ / NoCall (GT "."): no estimate (DEPTH: low mean mapping quality; LINKAGE: no
       read left after the read filters; DEPTH: the depths allow no decision, or the depth
       model is unavailable).
    6. FAIL (GT 0): evaluated; the target does not carry the alt.

    Parameters
    ----------
    method : str
        "LINKAGE", "DEPTH" or "MARKER".
    ref : str
        Reference allele.
    alt_depths : dict of str to int
        The site's candidate (or marker-site) alts, with their total reads.
    depth : int
        Total depth (DP).
    ref_depth : int
        Total reads with the reference allele (RD).
    estimate : SiteEstimate or None
        The estimate (None for MARKER sites).
    min_depth, min_ref_bc : int
        The LowCov and LowRefBC thresholds.

    Returns
    -------
    SiteCall
        The lines and the alleles the target carries.
    """
    is_marker = method == "MARKER"
    called = set() if is_marker or estimate is None else estimate.called_alts
    alleles = sorted(set(alt_depths) | called, key=_base_order)

    def usual_filter(alt: str) -> str:
        """FILTER of an alt the target does not carry, before the LowRefBC override."""
        if is_marker:
            return "RefVar"
        if estimate is None or estimate.status in ("NoCall", "LowMQ"):
            return estimate.status if estimate is not None else "NoCall"
        if method == "DEPTH" and estimate.alt_estimates.get(alt) is None:
            return "NoCall"
        return "FAIL"

    # 1. LowCov
    if depth < min_depth:
        return SiteCall(lines=[(alt, "LowCov", ".") for alt in alleles], carried=None)

    # 2. LowRefBC override
    if ref_depth < min_ref_bc:
        override = set(called)
        top_alt_called = not override
        if top_alt_called:
            override = {top_alt(alt_depths)}
        alleles = sorted(set(alleles) | override, key=_base_order)
        lines = [(alt, "LowRefBC", "1") if alt in override else (alt, usual_filter(alt), "0")
                 for alt in alleles]
        return SiteCall(lines=lines, carried=override, low_ref_bc=True,
                        top_alt_called=top_alt_called)

    # 2-6. The usual rules
    lines = []
    for alt in alleles:
        if alt in called:
            lines.append((alt, "PASS", "1"))
        else:
            filter_value = usual_filter(alt)
            lines.append((alt, filter_value, "." if filter_value in ("NoCall", "LowMQ")
                          else "0"))

    if is_marker:
        carried = {ref}
    elif estimate is None or not estimate.predicted:
        carried = None
    else:
        carried = set(estimate.predicted)
    return SiteCall(lines=lines, carried=carried)


# ------------------------------------------------------------------------------------------
# The pipeline
# ------------------------------------------------------------------------------------------

class CleanSweepFilter:
    """
    Call the target strain's variants from a BAM file and the outputs of ``cleansweep
    prepare`` (see the module docstring).

    Parameters
    ----------
    parameters : FilterParameters, optional
        Parameters. Defaults to the defaults of :class:`FilterParameters`.
    """

    def __init__(self, parameters: Optional[FilterParameters] = None):
        self.parameters = parameters or FilterParameters()
        self.warnings: List[str] = []

    def _warn(self, message: str) -> None:
        """Log a warning and keep it for the summary."""
        logging.warning(message)
        self.warnings.append(message)

    def run(
        self,
        bam: File,
        prepare: File,
        output: Directory,
        reference: Optional[File] = None,
        sample_name: Optional[str] = None,
        variants_only: bool = False,
        tmp_dir: Optional[Directory] = None,
        keep_tmp: bool = False,
        progress: bool = False,
        command: Optional[str] = None,
    ) -> FilterSummary:
        """
        Run the filter and write ``cleansweep.variants.vcf.gz`` (with its index) and
        ``cleansweep.filter.csp`` to ``output``.

        Parameters
        ----------
        bam : str or Path
            Indexed BAM file with MD tags, aligned to the reference of ``cleansweep prepare``.
        prepare : str or Path
            ``cleansweep.prepare.swp``.
        output : str or Path
            Output directory (created if needed).
        reference : str or Path, optional
            The reference FASTA the reads were aligned to. Defaults to
            ``cleansweep.reference.fa`` in the folder of ``prepare``.
        sample_name : str, optional
            Sample name of the VCF. Defaults to the SM of the BAM file's read group, or else
            the BAM file's name without extension.
        variants_only : bool
            Write only the positions with candidate or called alleles. Defaults to False
            (every covered position, which ``cleansweep collection`` needs).
        tmp_dir : str or Path, optional
            Directory for temporary files (the mpileup VCF). Defaults to ``output/tmp``.
        keep_tmp : bool
            Keep the temporary files. With an existing mpileup VCF written by the same
            commands in ``tmp_dir``, it is reused. Defaults to False.
        progress : bool
            Show progress bars. Defaults to False.
        command : str, optional
            The command line, for the outputs. Defaults to ``sys.argv``.

        Returns
        -------
        FilterSummary
            What was written to the .csp file.

        Raises
        ------
        ValueError
            If the inputs do not match, or the target's depth of coverage cannot be fitted.
        """
        params = self.parameters
        self.warnings = []
        command = " ".join(sys.argv) if command is None else command
        timings: Dict[str, float] = {}
        counts: Dict[str, object] = {}

        outdir = Path(output)
        outdir.mkdir(parents=True, exist_ok=True)
        tmp_dir = outdir.joinpath("tmp") if tmp_dir is None else Path(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # --- 1. Inputs ---
        reference = Path(prepare).parent.joinpath("cleansweep.reference.fa") \
            if reference is None else Path(reference)
        if not reference.exists():
            raise FileNotFoundError(f"Reference FASTA {reference} does not exist. Give the "
                                    "FASTA the reads were aligned to with --reference.")
        logging.info(f"Reading the prepare file {prepare}...")
        prepare_data = load_prepare(prepare, reference)
        contigs = prepare_data.contigs
        check_bam(bam, contigs)
        sample_name = sample_name or bam_sample_name(bam) or Path(bam).name.removesuffix(".bam")
        markers = MarkerIndex(prepare_data.markers, window=params.window)
        filters = params.read_filters()
        logging.info(f"Sample {sample_name}: target contigs {', '.join(contigs)}, "
                     f"{len(prepare_data.markers)} markers, {len(prepare_data.gaps)} gaps.")

        # --- 2. bcftools mpileup and the alleles with enough reads ---
        t_start = time()
        mpileup_vcf = run_mpileup(bam, reference, contigs, tmp_dir.joinpath(MPILEUP_NAME),
                                  min_base_quality=params.min_base_quality,
                                  threads=params.threads, reuse=keep_tmp)
        timings["mpileup"] = time() - t_start
        alleles = read_mpileup_alleles(mpileup_vcf, params.min_alt_bc)
        alleles = alleles[alleles["contig"].isin(list(contigs))].reset_index(drop=True)
        alleles["is_marker_site"] = self._per_contig(alleles, markers.is_marker_site)
        logging.info(f"{len(alleles)} alt alleles with at least {params.min_alt_bc} reads, "
                     f"{int(alleles.is_marker_site.sum())} of them at marker sites.")

        # --- 3. The target's depth of coverage ---
        logging.info("Fitting the target's depth of coverage at the gaps...")
        coverage = fit_coverage(bam, prepare_data.gaps, contigs, filters,
                                n_sites=params.n_coverage_sites, lower=params.coverage_lower,
                                upper=params.coverage_upper, random_state=params.seed,
                                threads=params.threads)
        timings["coverage_fit"] = coverage.seconds
        if not coverage.converged:
            self._warn(f"The fit of the target's depth of coverage did not converge: "
                       f"{coverage.message}")
        logging.info(f"Target depth of coverage: NB(r={coverage.r:.4g}, p={coverage.p:.4g}), "
                     f"mean {coverage.mean:.1f}; median {coverage.median:g} over "
                     f"{coverage.n_sites} gap positions, {coverage.n_central} central.")

        # --- 4. Which candidates have SNP markers nearby ---
        alleles["has_markers"] = self._per_contig(alleles, markers.has_nearby_markers)
        is_candidate = ~alleles["is_marker_site"]
        is_depth_candidate = is_candidate & ~alleles["has_markers"]

        # --- 5. Filtered depths at the DEPTH candidates and the background sites ---
        t_start = time()
        background = background_sites(
            alleles.loc[alleles.is_marker_site, ["contig", "position"]],
            params.background_sites, block_size=params.background_block_size,
            random_state=params.seed)
        counted_sites = pd.concat([alleles.loc[is_depth_candidate, ["contig", "position"]],
                                   background], ignore_index=True).drop_duplicates()
        filtered_counts = filtered_base_counts(
            bam, counted_sites, filters, threads=params.threads,
            max_chunk_span=params.max_chunk_span, batch_size=params.count_batch_size)
        alleles = with_filtered_depths(alleles, filtered_counts)
        timings["filtered_counts"] = time() - t_start

        # --- 6. The depth of background alleles and the prior of the DEPTH model ---
        t_start = time()
        is_background_allele = alleles.is_marker_site & pd.MultiIndex.from_frame(
            alleles[["contig", "position"]]).isin(pd.MultiIndex.from_frame(background))
        background_alleles = alleles.loc[is_background_allele,
                                         ["contig", "position", "alt_allele",
                                          "filtered_alt_depth"]] \
            .rename(columns={"filtered_alt_depth": "alt_depth"}).reset_index(drop=True)
        depth_model, mode = self._depth_model(prepare_data, coverage, background_alleles)

        depth_candidates = alleles[is_depth_candidate]
        log_lik = pd.DataFrame({"target": np.nan, "background": np.nan}, index=alleles.index)
        prior_fit = None
        if depth_model is not None and not depth_candidates.empty:
            log_lik.loc[depth_candidates.index] = depth_model.log_likelihoods(
                depth_candidates.filtered_ref_depth.to_numpy(),
                depth_candidates.filtered_alt_depth.to_numpy()).to_numpy()
            try:
                prior_fit = fit_target_prior(log_lik.loc[depth_candidates.index])
                if not prior_fit.converged:
                    self.warnings.append("The EM estimating π did not converge.")
                logging.info(f"π = {prior_fit.prior:.4g}, from {prior_fit.n_used} candidates "
                             "without markers.")
            except ValueError as error:
                self._warn(f"{error} Candidates without markers get no call.")
        timings["prior_fit"] = time() - t_start

        # --- 7. Estimate every candidate site, in two passes ---
        sites = build_sites(alleles[is_candidate], log_lik)
        estimator = AlleleFractionEstimator(
            bam, markers, params.estimator_settings(), coverage_r=coverage.r,
            coverage_p=coverage.p, depth_model=depth_model,
            target_prior=None if prior_fit is None else prior_fit.prior)
        logging.info(f"Estimating {len(sites)} candidate sites "
                     f"({sum(site.has_markers for site in sites)} with markers)...")
        estimates, pass_counts = estimator.estimate_two_passes(
            sites, threads=params.threads, exclude_called=params.exclude_called_variants,
            progress=progress)
        timings["pass1"] = pass_counts.pass1_seconds
        timings["pass2"] = pass_counts.pass2_seconds

        # --- 8. Calls, FILTER and GT ---
        site_outputs, call_counts = self._site_outputs(alleles, estimates, markers,
                                                       filtered_counts)

        # --- 9. Outputs ---
        t_start = time()
        vcf_path = outdir.joinpath(VCF_NAME)
        logging.info(f"Writing {vcf_path}...")
        writer_settings = WriterSettings(
            sample_name=sample_name, contigs=contigs, reference=str(reference),
            command=command, extra={"Prepare": str(Path(prepare).resolve()),
                                    "BAM": str(Path(bam).resolve())},
            min_depth=params.min_depth, variants_only=variants_only)
        marker_sites = {contig: np.unique(prepare_data.markers.loc[
            prepare_data.markers.contig == contig, "position"].to_numpy(np.int64))
            for contig in contigs}
        line_counts = write_variants_vcf(mpileup_vcf, vcf_path, site_outputs, marker_sites,
                                         writer_settings, tmp_dir, threads=params.threads)
        timings["writing"] = time() - t_start

        counts.update(self._counts(alleles, is_candidate, estimates, pass_counts,
                                   call_counts, line_counts))
        summary = self._summary(
            command, sample_name, bam, reference, prepare, prepare_data, variants_only,
            coverage, background_alleles, depth_model, mode, prior_fit,
            int(is_depth_candidate.sum()), counts, timings)
        save_summary(summary, outdir.joinpath(SUMMARY_NAME))

        if not keep_tmp:
            _remove_tmp(tmp_dir)
        logging.info("Done.")
        return summary

    # --------------------------------------------------------------------------------------
    # Steps
    # --------------------------------------------------------------------------------------

    @staticmethod
    def _per_contig(table: pd.DataFrame, function) -> np.ndarray:
        """Apply function(contig, positions) to the rows of each contig of table."""
        result = np.zeros(len(table), dtype=bool)
        for contig, rows in table.groupby("contig", sort=False).indices.items():
            result[rows] = function(contig, table["position"].to_numpy()[rows])
        return result

    def _depth_model(
        self,
        prepare_data: PrepareData,
        coverage: CoverageFit,
        background_alleles: pd.DataFrame,
    ) -> Tuple[Optional[DepthModel], str]:
        """
        The model of DEPTH sites, and its mode:

        - "target_only": prepare had no background references, so there are no marker sites;
          the KDE term is left out (the NB alone decides).
        - "kde": the NB and the KDE of the background alt depths.
        - "unavailable": there are background references but the KDE cannot be fitted (e.g.,
          fewer than 2 background sites); DEPTH sites get no call.
        """
        params = self.parameters
        if not prepare_data.has_backgrounds:
            logging.info("Prepare had no background references: candidates without markers "
                         "are decided from the target's depth of coverage alone.")
            return DepthModel(coverage.r, coverage.p, background_kde=None,
                              cutoff_quantile=params.depth_cutoff_quantile), "target_only"
        try:
            kde = fit_background_kde(background_alleles["alt_depth"].to_numpy(dtype=float))
        except ValueError as error:
            self._warn(f"The depth of background alleles cannot be estimated ({error}). "
                       "Candidates without markers get no call (NoCall).")
            return None, "unavailable"
        return DepthModel(coverage.r, coverage.p, background_kde=kde,
                          cutoff_quantile=params.depth_cutoff_quantile), "kde"

    def _site_outputs(
        self,
        alleles: pd.DataFrame,
        estimates: Sequence[SiteEstimate],
        markers: MarkerIndex,
        filtered_counts: pd.DataFrame,
    ) -> Tuple[Dict[str, Dict[int, SiteOutput]], Counter]:
        """The lines to write at each site with candidate or marker-site alleles."""
        params = self.parameters
        estimate_of = {(estimate.contig, estimate.position): estimate for estimate in estimates}
        counted = {key: row for key, row in zip(filtered_counts.index,
                                                filtered_counts.to_numpy())}
        outputs: Dict[str, Dict[int, SiteOutput]] = {}
        call_counts = Counter()

        for (contig, position), rows in alleles.groupby(["contig", "position"], sort=False):
            first = rows.iloc[0]
            ref = first.ref_allele
            if first.is_marker_site:
                method = "MARKER"
            else:
                method = "LINKAGE" if first.has_markers else "DEPTH"
            estimate = estimate_of.get((contig, position))
            alt_depths = dict(zip(rows.alt_allele, rows.alt_depth.astype(int)))
            call = call_site(method, ref, alt_depths, int(first.depth), int(first.ref_depth),
                             estimate, params.min_depth, params.min_ref_bc)

            # Counts for the summary
            if call.low_ref_bc:
                call_counts["low_ref_bc_sites"] += 1
                call_counts["low_ref_bc_marker_sites" if method == "MARKER"
                            else "low_ref_bc_candidate_sites"] += 1
                call_counts["low_ref_bc_top_alt"] += call.top_alt_called
            if estimate is not None and estimate.status != "ok":
                call_counts[f"{method.lower()}_{estimate.status.lower()}_sites"] += 1

            site_info = self._site_info(method, ref, contig, position, call, estimate, markers,
                                        counted.get((contig, position)))
            lines = [OutputLine(alt, filter_value, gt,
                                self._line_info(method, alt, estimate,
                                                counted.get((contig, position))))
                     for alt, filter_value, gt in call.lines]
            outputs.setdefault(contig, {})[int(position)] = SiteOutput(
                int(position), method, lines, site_info)

        return outputs, call_counts

    @staticmethod
    def _site_info(
        method: str,
        ref: str,
        contig: str,
        position: int,
        call: SiteCall,
        estimate: Optional[SiteEstimate],
        markers: MarkerIndex,
        counts: Optional[np.ndarray],
    ) -> Dict[str, object]:
        """Site-level INFO values."""
        n_marker_positions, n_strains = markers.nearby_counts(contig, [position])
        info = {
            "METHOD": method,
            "TA": tuple(sorted(call.carried, key=_base_order)) if call.carried else None,
            "MULTI": True if call.carried and len(call.carried) >= 2 else None,
            "NMARK": int(n_marker_positions[0]),
            "NSTRAIN": int(n_strains[0]),
        }
        if counts is not None:
            info["FDP"] = int(counts.sum())
            info["FRD"] = int(counts[_count_column(ref)])
        if method == "LINKAGE" and estimate is not None:
            info["NREADS"] = estimate.n_reads
            if estimate.pass2:
                info["EXCL"] = estimate.excluded_positions
            fractions = estimate.allele_fractions
            if fractions is not None:
                if ref in fractions.index:
                    info["TRD"] = int(round(fractions.loc[ref, "count"]))
                    info["RAF"] = _float(fractions.loc[ref, "mode"])
                info["MLOD"] = _float(fractions["mlod"].iloc[0])
        elif method == "DEPTH" and estimate is not None:
            info["MMQ"] = _float(estimate.mean_mapping_quality)
            if estimate.predicted is not None:
                info["RAF"] = 1.0 if ref in estimate.predicted else 0.0
        return info

    @staticmethod
    def _line_info(
        method: str,
        alt: str,
        estimate: Optional[SiteEstimate],
        counts: Optional[np.ndarray],
    ) -> Dict[str, object]:
        """Allele-level INFO values."""
        info = {}
        if counts is not None:
            info["FAD"] = int(counts[_count_column(alt)])
        if estimate is None:
            return info
        if method == "LINKAGE" and estimate.allele_fractions is not None \
                and alt in estimate.allele_fractions.index:
            row = estimate.allele_fractions.loc[alt]
            info.update({"TAD": int(round(row["count"])), "AF": _float(row["mode"]),
                         "AFLO": _float(row["lower"]), "AFHI": _float(row["upper"])})
        elif method == "DEPTH":
            fractions = estimate.alt_estimates.get(alt)
            if fractions is not None:
                info.update({"AF": _float(fractions.loc[alt, "mode"]),
                             "PT": _float(fractions.loc[alt, "mean"])})
        return info

    def _counts(
        self,
        alleles: pd.DataFrame,
        is_candidate: pd.Series,
        estimates: Sequence[SiteEstimate],
        pass_counts: PassCounts,
        call_counts: Counter,
        line_counts: Counter,
    ) -> Dict[str, object]:
        """The counts of the summary."""
        positions = alleles[["contig", "position"]]
        candidates = alleles[is_candidate]
        with_markers = candidates[candidates.has_markers]
        without_markers = candidates[~candidates.has_markers]

        def n_positions(table: pd.DataFrame) -> int:
            return int(len(table[["contig", "position"]].drop_duplicates()))

        checked = [estimate for estimate in estimates if estimate.allele_fractions is not None
                   and not np.isnan(estimate.allele_fractions["p_multiallelic"].iloc[0])]

        return {
            "mpileup_alleles": int(len(alleles)),
            "mpileup_positions": n_positions(positions),
            "marker_site_alleles": int(alleles.is_marker_site.sum()),
            "marker_site_positions": n_positions(alleles[alleles.is_marker_site]),
            "candidate_alleles_with_markers": int(len(with_markers)),
            "candidate_alleles_without_markers": int(len(without_markers)),
            "candidate_positions_with_markers": n_positions(with_markers),
            "candidate_positions_without_markers": n_positions(without_markers),
            "sites_per_method": {method: int(line_counts[("sites_method", method)])
                                 for method in ("LINKAGE", "DEPTH", "MARKER")},
            "lines_per_filter": {name: int(value) for (kind, name), value in line_counts.items()
                                 if kind == "lines"},
            "calls_per_filter": {name: int(value) for (kind, name), value in line_counts.items()
                                 if kind == "calls"},
            "calls_per_method": {name: int(value) for (kind, name), value in line_counts.items()
                                 if kind == "calls_method"},
            "multiallelic_sites": {name: int(value) for (kind, name), value
                                   in line_counts.items() if kind == "multi"},
            "depth_check_sites": len(checked),
            "depth_check_single_allele_sites": sum(
                estimate.allele_fractions["p_multiallelic"].iloc[0] < 0.5
                for estimate in checked),
            "two_passes": asdict(pass_counts),
            "low_ref_bc_sites": int(call_counts["low_ref_bc_sites"]),
            "low_ref_bc_marker_sites": int(call_counts["low_ref_bc_marker_sites"]),
            "low_ref_bc_candidate_sites": int(call_counts["low_ref_bc_candidate_sites"]),
            "low_ref_bc_top_alt_calls": int(call_counts["low_ref_bc_top_alt"]),
            "no_call_sites": {key: int(value) for key, value in call_counts.items()
                              if key.endswith(("_nocall_sites", "_lowmq_sites"))},
        }

    def _summary(
        self, command, sample_name, bam, reference, prepare, prepare_data, variants_only,
        coverage, background_alleles, depth_model, mode, prior_fit, n_depth_candidates, counts,
        timings,
    ) -> FilterSummary:
        """Build the summary written to the .csp file."""
        params = self.parameters
        dist = coverage.distribution
        gap_length = prepare_data.gap_length()
        contigs = pd.DataFrame({
            "length": pd.Series(prepare_data.contigs),
            "gap_length": gap_length,
        })
        contigs["marker_sites"] = [prepare_data.markers.loc[
            prepare_data.markers.contig == contig, "position"].nunique() for contig in contigs.index]
        is_snp = (prepare_data.markers.ref != ".") & (prepare_data.markers.alt != ".")
        contigs["snp_markers"] = [int((is_snp & (prepare_data.markers.contig == contig)).sum())
                                  for contig in contigs.index]

        kde = None if depth_model is None else depth_model.background_kde
        return FilterSummary(
            version=__version__,
            command=command,
            date=datetime.now().isoformat(timespec="seconds"),
            sample_name=sample_name,
            inputs={"bam": str(Path(bam).resolve()), "reference": str(Path(reference).resolve()),
                    "prepare": str(Path(prepare).resolve()),
                    "prepare_format_version": prepare_data.format_version},
            parameters={**asdict(params), "variants_only": variants_only},
            contigs=contigs,
            coverage=CoverageSummary(
                r=coverage.r, p=coverage.p, mean=coverage.mean, variance=coverage.variance,
                q025=float(dist.ppf(0.025)), q975=float(dist.ppf(0.975)),
                median=coverage.median, lower_depth=coverage.lower_depth,
                upper_depth=coverage.upper_depth, n_sites=coverage.n_sites,
                n_central=coverage.n_central, converged=coverage.converged,
                message=coverage.message, depths=coverage.depths),
            background=BackgroundSummary(
                sites=background_alleles,
                n_sites=int(len(background_alleles[["contig", "position"]].drop_duplicates())),
                bandwidth=None if kde is None else float(np.sqrt(kde.covariance[0, 0])),
                used=mode == "kde"),
            depth_model=DepthModelSummary(
                mode=mode,
                prior=None if prior_fit is None else prior_fit.prior,
                n_candidates=n_depth_candidates,
                n_used=0 if prior_fit is None else prior_fit.n_used,
                converged=None if prior_fit is None else prior_fit.converged,
                n_iterations=None if prior_fit is None else prior_fit.n_iterations,
                depth_cutoff=float(dist.ppf(params.depth_cutoff_quantile))),
            counts=counts,
            timings=timings,
            warnings=list(self.warnings),
        )


# ------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------

def with_filtered_depths(alleles: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """
    Add the filtered depths (the reads the estimator would use) to allele rows.

    Parameters
    ----------
    alleles : pandas.DataFrame
        Alleles, with columns ``contig``, ``position``, ``ref_allele`` and ``alt_allele``.
    counts : pandas.DataFrame
        Output of :func:`cleansweep.reads.filtered_base_counts` (indexed by contig and
        position, columns A, C, G, T and other). Positions that were not counted may be
        missing.

    Returns
    -------
    pandas.DataFrame
        ``alleles`` with columns ``filtered_ref_depth``, ``filtered_alt_depth`` and
        ``filtered_depth`` (floats; NaN where the position was not counted). An allele other
        than A, C, G or T (e.g., an N in the reference) counts the reads with any other base.
    """
    index = pd.MultiIndex.from_arrays([alleles["contig"].astype(str).to_numpy(),
                                       alleles["position"].to_numpy(dtype=np.int64)])
    rows = counts.reindex(index)
    is_counted = rows.notna().all(axis=1).to_numpy()
    values = rows.fillna(0).to_numpy(dtype=float)
    row_numbers = np.arange(len(alleles))

    def allele_depths(column: pd.Series) -> np.ndarray:
        columns = np.array([_count_column(allele) for allele in column], dtype=int)
        return np.where(is_counted, values[row_numbers, columns], np.nan)

    return alleles.assign(
        filtered_ref_depth=allele_depths(alleles["ref_allele"]),
        filtered_alt_depth=allele_depths(alleles["alt_allele"]),
        filtered_depth=np.where(is_counted, values.sum(axis=1), np.nan),
    )


def build_sites(candidates: pd.DataFrame, log_lik: pd.DataFrame) -> List[Site]:
    """
    Group candidate alleles into sites, one per position.

    Parameters
    ----------
    candidates : pandas.DataFrame
        Candidate alleles, with columns ``contig``, ``position``, ``ref_allele``,
        ``alt_allele``, ``has_markers``, ``filtered_ref_depth`` and ``filtered_alt_depth``.
    log_lik : pandas.DataFrame
        Log-likelihoods of the depth model (columns ``target`` and ``background``), indexed
        like ``candidates`` (NaN where not computed).

    Returns
    -------
    list of Site
        One per position, in the order of ``candidates``.
    """
    sites = []
    for (contig, position), rows in candidates.groupby(["contig", "position"], sort=False):
        first = rows.iloc[0]
        sites.append(Site(
            contig=str(contig), position=int(position), ref=first.ref_allele,
            has_markers=bool(first.has_markers),
            candidates=[CandidateAllele(
                alt=row.alt_allele, ref_depth=row.filtered_ref_depth,
                alt_depth=row.filtered_alt_depth,
                log_lik_target=log_lik.loc[index, "target"],
                log_lik_background=log_lik.loc[index, "background"])
                for index, row in rows.iterrows()],
        ))
    return sites


def _count_column(allele: str) -> int:
    """Column of an allele in the filtered counts (A, C, G, T, other)."""
    return COUNT_COLUMNS.index(allele) if allele in BASES else 4


def _float(value) -> Optional[float]:
    """A float, or None if it is NaN."""
    value = float(value)
    return None if np.isnan(value) else value


def _remove_tmp(tmp_dir: Path) -> None:
    """Remove the files the filter wrote to the temporary directory, and the directory if it
    is then empty."""
    for name in [MPILEUP_NAME, MPILEUP_NAME + ".csi", MPILEUP_NAME + ".json"]:
        tmp_dir.joinpath(name).unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except OSError:
        pass
