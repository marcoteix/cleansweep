"""
``cleansweep inspect``: statistics about a ``cleansweep filter`` run.

:class:`Inspector` reads the output VCF (one row per line; lines are never collapsed) and the
summary (.csp), and reports the counts per FILTER and per method, the multiallelic sites, the
nucleotide diversity, depth summaries, and the fitted models (see :meth:`Inspector.report`).
"""

from dataclasses import dataclass
from io import StringIO
from typing import Dict, Optional

import numpy as np
import pandas as pd

from cleansweep.mpileup import bcftools_query
from cleansweep.summary import FilterSummary, load_summary
from cleansweep.typing import File
from cleansweep.vcf import read_variants

#: Methods of the output VCF.
METHODS = ("LINKAGE", "DEPTH", "MARKER")


def describe(values: pd.Series) -> Dict[str, float]:
    """
    Summary statistics of numbers, ignoring missing values.

    Parameters
    ----------
    values : pandas.Series
        Numbers (NaN for missing).

    Returns
    -------
    dict
        count, mean, std, min, 25%, 50%, 75% and max (None where undefined).
    """
    values = pd.to_numeric(values, errors="coerce").dropna()
    stats = values.describe().to_dict() if len(values) else {"count": 0}
    return {key: (None if value is None or np.isnan(value) else float(value))
            for key, value in stats.items()}


@dataclass
class Inspector:
    """Statistics about a ``cleansweep filter`` run."""

    def report(self, vcf: File, cleansweep: Optional[File] = None) -> dict:
        """
        Statistics of the output VCF and, if given, of the summary (.csp).

        Parameters
        ----------
        vcf : str or Path
            ``cleansweep.variants.vcf.gz``.
        cleansweep : str or Path, optional
            ``cleansweep.filter.csp``.

        Returns
        -------
        dict
            JSON-serializable report: "VCF statistics" and, with the summary, "CleanSweep
            filter information".
        """
        report = {"VCF statistics": self.vcf_stats(vcf)}
        if cleansweep is not None:
            report["CleanSweep filter information"] = self.summary_info(load_summary(cleansweep))
        return _jsonable(report)

    # --------------------------------------------------------------------------------------
    # The VCF
    # --------------------------------------------------------------------------------------

    def vcf_stats(self, vcf: File) -> dict:
        """
        Statistics of the output VCF.

        Parameters
        ----------
        vcf : str or Path
            ``cleansweep.variants.vcf.gz``.

        Returns
        -------
        dict
            - "Lines per FILTER" and "Calls (GT 1) per FILTER", over every line;
            - "Sites by method": per method (LINKAGE, DEPTH, MARKER), the positions, the
              positions with a call, and the lines per FILTER;
            - "Multiallelic sites": per method, and MLOD statistics;
            - "Nucleotide diversity (pi)" (see :meth:`nucleotide_diversity`);
            - "Depths of called alleles" and "Depths of uncalled alleles": DP, FDP, AD, FAD
              and TAD at the lines of positions with candidate alleles.
        """
        # FILTER and GT of every line (millions at every covered position), read as text
        output = bcftools_query(vcf, "%FILTER\t[%GT]\n")
        lines = pd.read_csv(StringIO(output), sep="\t", header=None, names=["filter", "gt"],
                            dtype=str, keep_default_na=False) if output \
            else pd.DataFrame(columns=["filter", "gt"])

        # Every field of the lines at positions with candidate (or marker-site) alleles
        variants = read_variants(vcf, include='INFO/METHOD!="."')
        variants = variants[variants["METHOD"].isin(METHODS)]

        is_called = variants["gt"].eq("1")
        positions = variants.drop_duplicates(["chrom", "pos"])
        called_positions = variants[is_called].drop_duplicates(["chrom", "pos"])
        stats = {
            "Lines": int(len(lines)),
            "Lines per FILTER": lines["filter"].value_counts().to_dict(),
            "Calls (GT 1) per FILTER": lines.loc[lines["gt"].eq("1"), "filter"]
            .value_counts().to_dict(),
            "Called alleles": int(lines["gt"].eq("1").sum()),
            "Positions with a call": int(len(called_positions)),
        }

        stats["Sites by method"] = {
            method: {
                "Positions": int(positions["METHOD"].eq(method).sum()),
                "Positions with a call": int(called_positions["METHOD"].eq(method).sum()),
                "Lines per FILTER": variants.loc[variants["METHOD"].eq(method), "filter"]
                .value_counts().to_dict(),
            }
            for method in METHODS
        }

        multi = positions[positions["MULTI"]]
        stats["Multiallelic sites"] = {
            "Total": int(len(multi)),
            "Per method": multi["METHOD"].value_counts().to_dict(),
            "MLOD of sites where the depth check applied": describe(positions["MLOD"]),
            "Sites kept multiallelic by the depth check (MLOD >= 0)":
                int(positions["MLOD"].ge(0).sum()),
            "Sites collapsed to one allele by the depth check (MLOD < 0)":
                int(positions["MLOD"].lt(0).sum()),
        }

        stats["Nucleotide diversity (pi)"] = self.nucleotide_diversity(variants, vcf)

        depth_columns = ["DP", "FDP", "AD", "FAD", "TAD"]
        stats["Depths of called alleles"] = {column: describe(variants.loc[is_called, column])
                                             for column in depth_columns}
        stats["Depths of uncalled alleles"] = {
            column: describe(variants.loc[~is_called, column]) for column in depth_columns}
        return stats

    def nucleotide_diversity(self, variants: pd.DataFrame, vcf: File) -> float:
        """
        Nucleotide diversity (π) of the target strain: the expected proportion of positions at
        which two genomes of the target drawn at random differ.

        At each multiallelic site (MULTI), the per-site diversity is 1 - Σ f_a², where f_a
        are the fractions of the alleles the target carries (TA): AF for the alt alleles and
        RAF for the reference allele (LINKAGE), rescaled to sum to 1. DEPTH sites have no
        allele fractions, so their alleles are taken as equally frequent. The genome-wide π is
        the sum over sites divided by the target's length (from the ``##contig`` lines).

        Parameters
        ----------
        variants : pandas.DataFrame
            Lines of the positions with candidate alleles (see :func:`read_variants`).
        vcf : str or Path
            The VCF (for the contig lengths).

        Returns
        -------
        float
            π (0 without multiallelic sites).
        """
        import pysam

        with pysam.VariantFile(str(vcf)) as handle:
            genome_length = sum(contig.length or 0 for contig in handle.header.contigs.values())
        if genome_length <= 0:
            return float("nan")

        total = 0.0
        for _, site in variants[variants["MULTI"]].groupby(["chrom", "pos"]):
            carried = str(site["TA"].iloc[0]).split(",")
            fractions = []
            for allele in carried:
                if allele == site["ref"].iloc[0]:
                    fractions.append(site["RAF"].iloc[0])
                else:
                    fractions.append(site.loc[site["alt"].eq(allele), "AF"].max())
            fractions = np.asarray(fractions, dtype=float)
            if np.isnan(fractions).any() or fractions.sum() <= 0 \
                    or site["METHOD"].iloc[0] != "LINKAGE":
                fractions = np.ones(len(carried))
            fractions = fractions / fractions.sum()
            total += 1 - np.sum(fractions ** 2)
        return float(total / genome_length)

    # --------------------------------------------------------------------------------------
    # The summary
    # --------------------------------------------------------------------------------------

    def summary_info(self, summary: FilterSummary) -> dict:
        """
        The models, counts, timings and parameters of a run, from its summary.

        Parameters
        ----------
        summary : FilterSummary
            The summary (.csp).

        Returns
        -------
        dict
            The report section.
        """
        coverage = summary.coverage
        background_depths = summary.background.sites.get("alt_depth", pd.Series(dtype=float))
        return {
            "CleanSweep version": summary.version,
            "Date": summary.date,
            "Sample": summary.sample_name,
            "Inputs": summary.inputs,
            "Contigs": summary.contigs.reset_index(names="contig").to_dict(orient="records"),
            "Target depth of coverage (negative binomial)": {
                "r": coverage.r, "p": coverage.p, "mean": coverage.mean,
                "std": float(np.sqrt(coverage.variance)),
                "percentile_2.5": coverage.q025, "percentile_97.5": coverage.q975,
                "Median depth of the gap positions drawn": coverage.median,
                "Central depths": [coverage.lower_depth, coverage.upper_depth],
                "Gap positions drawn": coverage.n_sites,
                "Positions with a central depth": coverage.n_central,
                "Converged": coverage.converged,
            },
            "Depth of background alleles": {
                "Used": summary.background.used,
                "Background sites": summary.background.n_sites,
                "Alt depths": describe(background_depths),
                "KDE bandwidth": summary.background.bandwidth,
            },
            "Model of candidates without markers": {
                "Mode": summary.depth_model.mode,
                "Prior probability of a target variant (pi)": summary.depth_model.prior,
                "Candidates": summary.depth_model.n_candidates,
                "Candidates used to estimate pi": summary.depth_model.n_used,
                "Converged": summary.depth_model.converged,
                "Depth cut-off": summary.depth_model.depth_cutoff,
            },
            "Depth check": {
                "Sites where it applied": summary.counts.get("depth_check_sites"),
                "Sites collapsed to one allele": summary.counts.get(
                    "depth_check_single_allele_sites"),
            },
            "Two passes": summary.counts.get("two_passes"),
            "LowRefBC": {
                "Sites": summary.counts.get("low_ref_bc_sites"),
                "Marker sites": summary.counts.get("low_ref_bc_marker_sites"),
                "Candidate sites": summary.counts.get("low_ref_bc_candidate_sites"),
                "Sites where the top alt was called": summary.counts.get(
                    "low_ref_bc_top_alt_calls"),
            },
            "Counts": summary.counts,
            "Timings (s)": summary.timings,
            "Warnings": summary.warnings,
            "Parameters": summary.parameters,
        }


def _jsonable(value):
    """Convert numpy and pandas values to plain Python, recursively."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    return value
