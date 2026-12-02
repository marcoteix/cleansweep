"""The CleanSweep variant filter (``cleansweep filter``)."""
from dataclasses import dataclass
from typing import Literal, Union
from cleansweep.coverage import CoverageEstimator
from cleansweep.mcmc import BaseCountFilter
from cleansweep.typing import File, Directory
from cleansweep.augment import AugmentVariantCalls
from pathlib import Path
import pandas as pd
import joblib
import shutil
import logging
from copy import deepcopy

class NucmerSNPFilter:
    """Flags variants found at positions where the reference genomes differ.

    ``cleansweep prepare`` aligns the background references to the target
    reference and records the positions where they differ (SNPs between
    references). At those positions, reads from a background strain can look
    like a variant of the target strain, so such variants are flagged.
    """

    def __init__(self):
        pass

    def filter(
        self,
        vcf: pd.DataFrame,
        nucmer_snps: pd.DataFrame
    ) -> pd.DataFrame:
        """Flag variants at positions of SNPs between references.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Variants, with a ``pos`` column.
        nucmer_snps : pandas.DataFrame
            SNPs between the references, with a ``pos`` column (position in the
            target reference), from the ``cleansweep prepare`` output.

        Returns
        -------
        pandas.DataFrame
            A copy of ``vcf`` with a ``snp_filter`` column: ``"FAIL"`` if the
            position is in ``nucmer_snps``, ``"PASS"`` otherwise.
        """

        logging.debug(
            f"Found {len(nucmer_snps)} SNPs among reference sequences."
        )

        # Fail SNPs in the input VCF also present in the set of nucmer SNPs
        return vcf.assign(
            snp_filter = vcf.pos \
                .isin(
                    nucmer_snps.pos
                ).replace(
                    {
                        True: "FAIL",
                        False: "PASS"
                    }
                )
        )


@dataclass
class VCFFilter:
    """Finds the variants of the target strain in a Pilon VCF from a plate sweep.

    :meth:`fit` runs the whole filter:

    1. estimates the depth of coverage of the target strain at sites unique to
       it (:class:`~cleansweep.coverage.CoverageEstimator`);
    2. selects candidate variants (:class:`~cleansweep.augment.AugmentVariantCalls`);
    3. flags candidates with low coverage, low allele depths, or at positions
       where the references differ (:class:`NucmerSNPFilter`);
    4. scores the remaining candidates by comparing their allele depths with
       the depth of coverage of the target strain
       (:class:`~cleansweep.mcmc.BaseCountFilter`);
    5. assigns a FILTER value to each candidate (see :meth:`__add_filter_tag`).

    Parameters
    ----------
    method : {"fast", "mixture"}, optional
        How the depth of coverage distribution of the target strain is fitted:
        ``"fast"`` fits it to the sites unique to the target strain;
        ``"mixture"`` fits a mixture model to the candidate variants with MCMC.
        Defaults to ``"mixture"``.
    random_state : int, optional
        Random seed. Defaults to 23.

    Attributes
    ----------
    query_coverage : float
        Estimated depth of coverage of the target strain.
    coverage_estimator : cleansweep.coverage.CoverageEstimator
        Fitted coverage estimator.
    nucmer_filter : NucmerSNPFilter
        Filter of SNPs between references.
    basecount_filter : cleansweep.mcmc.BaseCountFilter
        Fitted allele depth filter.
    """

    method: Literal["fast", "mixture"] = "mixture"
    random_state: int = 23

    def fit(
        self,
        query: str,
        vcf: File,
        gaps: pd.DataFrame,
        nucmer_snps: pd.DataFrame,
        tmp_dir: Directory,
        *,
        n_coverage_sites: int = 100000,
        min_depth: int = 0,
        min_alt_bc: int = 0,
        min_ref_bc: int = 0,
        max_overdispersion: float = 0.7,
        downsampling: Union[int, float] = 1.0,
        chains: int = 5,
        draws: int = 10000,
        burn_in: int = 1000,
        power: float = 0.975,
        threads: int = 5,
        engine: str = "pymc",
        overdispersion_bias: int = 1,
    ) -> pd.DataFrame:
        """Filter the candidate variants of one contig of the target strain.

        Parameters
        ----------
        query : str
            Contig of the target strain to filter.
        vcf : File
            Pilon VCF file, bgzip-compressed and indexed.
        gaps : pandas.DataFrame
            Regions unique to the target strain, from the ``cleansweep prepare``
            output (see :meth:`cleansweep.coverage.CoverageEstimator.fit`).
        nucmer_snps : pandas.DataFrame
            SNPs between references, from the ``cleansweep prepare`` output.
        tmp_dir : Directory
            Folder for temporary files. Deleted at the end of this method.
        n_coverage_sites : int, optional
            Maximum number of sites used to estimate the depth of coverage.
            Defaults to 100000.
        min_depth : int, optional
            Candidates with a lower depth of coverage get ``LowCov``; sites with a
            lower depth are also ignored when estimating the depth of coverage.
            Defaults to 0.
        min_alt_bc : int, optional
            Minimum alternate allele depth. Sites with more non-reference reads
            than this are candidates; candidates with fewer get ``LowAltBC``.
            Defaults to 0.
        min_ref_bc : int, optional
            Candidates with a lower reference allele depth pass without scoring.
            Defaults to 0.
        max_overdispersion : float, optional
            Upper limit of the scaled overdispersion in the mixture model (see
            :class:`~cleansweep.mcmc.BaseCountFilter`). Defaults to 0.7.
        downsampling : int or float, optional
            Number (or fraction, if at most 1) of candidates used to fit the
            mixture model. Defaults to 1.0.
        chains, draws, burn_in, threads, engine, overdispersion_bias
            MCMC options, see :class:`~cleansweep.mcmc.BaseCountFilter`.
        power : float, optional
            Width of the central interval of the depth distribution in which the
            alternate allele depth must fall. Defaults to 0.975.

        Returns
        -------
        pandas.DataFrame
            The candidate variants, as returned by
            :meth:`cleansweep.vcf.VCF.read`, with these extra columns:
            ``low_cov``, ``low_alt_bc``, ``low_ref_bc`` (booleans),
            ``snp_filter``, ``p_alt`` (the score, NA for unscored candidates)
            and ``cleansweep_filter`` (the FILTER value).
        """

        # Step 1: estimate the coverage of the background strain

        logging.info(f"Estimating the mean depth of coverage for {query}...")

        self.coverage_estimator = CoverageEstimator(
            random_state = self.random_state
        )

        self.query_coverage = self.coverage_estimator \
            .fit(
                vcf = vcf,
                query = query,
                gaps = gaps,
                n_lines = n_coverage_sites,
                min_depth = min_depth,
                use_mle = (self.method == "fast")
            )

        # Step 2: include sites with a non-reference base count > alpha regardless
        # of if these were called as variants according to Pilon

        augment = AugmentVariantCalls()

        # Path to the augmented VCF
        Path(tmp_dir).mkdir(
            exist_ok = True,
            parents = True
        )

        augmented_vcf = Path(tmp_dir) \
            .joinpath(
                "cleansweep.augmented.vcf"
            )
        vcf = augment.augment(
            vcf = vcf,
            query = query,
            min_alt_bc = min_alt_bc,
            output = augmented_vcf
        )

        # Delete tmp directory
        shutil.rmtree(
            tmp_dir
        )

        # Step 3: exclude low coverage variants and variants with an alternate allele
        # base count < min_alt_bc. Pass variants with a reference allele base count <
        # min_ref_bc and ignore them on the following steps

        logging.debug(
            "Finding low coverage variants and those with low alt and ref base counts"
        )

        vcf = vcf.assign(
            low_cov = vcf.depth.lt(min_depth),
            low_alt_bc = vcf.alt_bc.lt(min_alt_bc),
            low_ref_bc = vcf.ref_bc.lt(min_ref_bc)
        )

        logging.info(
            f"Found {vcf.low_cov.sum()} low coverage variants, {vcf.low_alt_bc.sum()} variants \
with low alternate base counts, and {vcf.low_ref_bc.sum()} variants with low reference base counts."
        )

        # Step 4: exclude SNPs between the reference sequences (from nucmer alignments)

        self.nucmer_filter = NucmerSNPFilter()
        vcf = self.nucmer_filter.filter(
            vcf = vcf,
            nucmer_snps = nucmer_snps
        )

        logging.info(
            f"Filtered out {vcf.snp_filter.ne('PASS').sum()} variants also found in the \
reference sequences."
        )

        # Step 5: filter SNPs based on allele depths

        self.basecount_filter = BaseCountFilter(
            chains=chains,
            draws=draws,
            burn_in=burn_in,
            random_state=self.random_state,
            power=power,
            threads=threads,
            engine=engine,
            overdispersion_bias=overdispersion_bias,
            max_overdispersion = max_overdispersion
        )

        # Fit and get the probabilities of the query having the alternate allele
        mcmc_vcf = vcf[
            ~vcf.low_ref_bc & \
            ~vcf.low_cov & \
            vcf.snp_filter.eq("PASS")
        ]

        p_alt = self.basecount_filter.fit(
            vcf = mcmc_vcf,
            downsampling = downsampling,
            query_coverage_estimate = self.query_coverage,
            method = self.method,
            distribution = self.coverage_estimator.distribution_,
        )

        # Join the probabilities with the full VCF DataFrame
        vcf = vcf.drop(
                columns = "p_alt",
                errors = "ignore"
            ).join(
                p_alt.rename("p_alt")
            )

        return self.__add_filter_tag(
            vcf = vcf,
            bias = 0
        )

    def save_samples(self, path: File) -> None:
        """Save the MCMC samples with joblib (``"mixture"`` method only).

        Does nothing if the filter was not fitted with the ``"mixture"`` method.

        Parameters
        ----------
        path : File
            Output file (``cleansweep.posterior.swp`` in ``cleansweep filter``).
        """

        if hasattr(self, "basecount_filter") and (self.method == "mixture"):

            logging.debug(
                f"Saving MCMC sampling results to {str(path)}..."
            )

            joblib.dump(
                deepcopy(self.basecount_filter.sampling_results),
                path,
                compress=5
            )

    def save(self, path: File) -> None:
        """Save this fitted filter with joblib.

        The saved object is read by ``cleansweep inspect``.

        Parameters
        ----------
        path : File
            Output file (``cleansweep.filter.swp`` in ``cleansweep filter``).
        """

        logging.debug(
            f"Saving CleanSweep filter as {str(path)}..."
        )

        joblib.dump(
            deepcopy(self),
            path,
            compress=5
        )

    def __add_filter_tag(
        self,
        vcf: pd.DataFrame,
        bias: float
    ) -> pd.DataFrame:
        """Assign a CleanSweep FILTER value to each candidate variant.

        Rules are applied in this order, so later rules win:

        1. ``PASS`` if the score is at least ``bias``, ``FAIL`` otherwise
           (including unscored candidates);
        2. ``LowAltBC`` if the alternate allele depth is below the minimum;
        3. ``RefVar`` if the position is a SNP between references;
        4. ``PASS`` if the reference allele depth is below the minimum;
        5. ``LowCov`` if the depth of coverage is below the minimum.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Candidates with ``p_alt``, ``low_alt_bc``, ``snp_filter``,
            ``low_ref_bc`` and ``low_cov`` columns.
        bias : float
            Minimum score for ``PASS``.

        Returns
        -------
        pandas.DataFrame
            A copy of ``vcf`` with a ``cleansweep_filter`` column.
        """

        vcf = vcf.assign(
            cleansweep_filter = vcf.p_alt \
                .ge(bias) \
                .replace(
                    {
                        True: "PASS",
                        False: "FAIL"
                    }
                )
            )
        vcf.loc[
            vcf.low_alt_bc,
            "cleansweep_filter"
        ] = "LowAltBC"
        vcf.loc[
            vcf.snp_filter.eq("FAIL"),
            "cleansweep_filter"
        ] = "RefVar"
        vcf.loc[
            vcf.low_ref_bc,
            "cleansweep_filter"
        ] = "PASS"
        vcf.loc[
            vcf.low_cov,
            "cleansweep_filter"
        ] = "LowCov"

        return vcf
