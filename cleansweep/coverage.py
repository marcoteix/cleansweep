"""Estimation of the depth of coverage of the target strain."""
from functools import partial
import random
import pandas as pd
import numpy as np
from typing import Tuple, Union
from cleansweep.vcf import get_info_value
from cleansweep.typing import File
from scipy import stats as sps
from scipy.optimize import minimize
from scipy.special import gammaln
from numpy.typing import ArrayLike
from dataclasses import dataclass
import subprocess
import io
import logging

@dataclass
class CoverageEstimator:
    """Estimates the depth of coverage of the target strain.

    The depth of coverage is measured at sites that only the target strain has
    (the "gaps" found by ``cleansweep prepare``: regions of the target reference
    that no background reference aligns to). At those sites, every read comes
    from the target strain, so their depths show how deeply the target strain
    was sequenced.

    Parameters
    ----------
    random_state : int, optional
        Seed used to pick the sites. Defaults to 23.

    Attributes
    ----------
    depths : numpy.ndarray
        Depths of coverage read by :meth:`read` (before removing low coverage
        sites).
    distribution_ : scipy.stats.rv_discrete or None
        Negative Binomial distribution fitted by :meth:`fit` (only when
        ``use_mle=True``), otherwise None.
    r, p : float
        Negative Binomial parameters (number of successes and success
        probability, as in :data:`scipy.stats.nbinom`). Only set when
        ``use_mle=True``.
    """

    random_state: int = 23

    def fit(
        self,
        vcf: File,
        query: str,
        gaps: pd.DataFrame,
        n_lines: int = 100000,
        min_depth: int = 0,
        **kwargs
    ) -> float:
        """Estimate the depth of coverage of the target strain from a VCF file.

        Parameters
        ----------
        vcf : File
            Pilon VCF file (bgzip-compressed and indexed) with a ``DP`` INFO tag
            at every site.
        query : str
            Contig of the target strain.
        gaps : pandas.DataFrame
            Regions of the target strain not shared with any background strain,
            from the ``cleansweep prepare`` output: indexed by ``start`` with an
            ``end`` column (1-based, inclusive; ``end`` is -1 for "until the end
            of the contig").
        n_lines : int, optional
            Maximum number of sites used. Defaults to 100000.
        min_depth : int, optional
            Sites with a lower depth are ignored. Defaults to 0.
        **kwargs
            Passed to :meth:`estimate` (e.g. ``use_mle=True``).

        Returns
        -------
        float
            Median depth of coverage of the target strain.
        """

        # Read depths from a VCF file
        depths = self.read(
            vcf = vcf,
            query = query,
            gaps = gaps,
            n_lines = n_lines
        )

        # Remove NaNs
        depths = depths[~np.isnan(depths)]
        # Remove low coverage sites
        depths = depths[depths >= min_depth]

        query_coverage, self.distribution_ = self.estimate(
            depths,
            **kwargs
        )

        return query_coverage

    def read(
        self,
        vcf: File,
        query: str,
        gaps: pd.DataFrame,
        n_lines: int = 100000
    ) -> ArrayLike:
        """Read the depth of coverage of a random sample of sites in the gaps.

        Parameters
        ----------
        vcf : File
            Pilon VCF file, bgzip-compressed and indexed.
        query : str
            Contig of the target strain.
        gaps : pandas.DataFrame
            Regions to read, as in :meth:`fit`.
        n_lines : int, optional
            Maximum number of sites read. Defaults to 100000.

        Returns
        -------
        numpy.ndarray
            Depth of coverage (``DP``) of each sampled site. Also stored in
            :attr:`depths`.
        """

        # Load VCF and downsample

        logging.debug(
            f"Downsampling {str(vcf)} to {n_lines} lines..."
        )

        vcf_df = self.downsample_vcf_depths(
            vcf = vcf,
            query = query,
            gaps = gaps,
            n_lines = n_lines
        )

        logging.debug(
            f"The downsampled VCF has {len(vcf_df)} variants."
        )

        # Exctract depth of coverage at each position
        self.depths = vcf_df[7].apply(
            partial(
                get_info_value,
                tag = "DP",
                dtype = int
            )
        ).values

        logging.debug(
            f"Got {len(self.depths)} valid depths of coverage."
        )

        return self.depths

    def estimate(
        self,
        depths: ArrayLike,
        use_mle: bool = False,
        **kwargs
    ) -> Tuple[float, Union[None, sps.rv_discrete]]:
        """Summarise depths of coverage.

        Parameters
        ----------
        depths : array-like
            Depths of coverage of the target strain.
        use_mle : bool, optional
            If True, also fits a Negative Binomial distribution to the depths by
            maximum likelihood (see :meth:`_fit_nbinom_mle`) and stores its
            parameters in :attr:`r` and :attr:`p`. Defaults to False.
        **kwargs
            Ignored.

        Returns
        -------
        tuple
            The median depth, and the fitted distribution (a frozen
            :data:`scipy.stats.nbinom`) or None if ``use_mle`` is False.
        """

        dist = None

        if use_mle:
            r, p = self._fit_nbinom_mle(depths)
            logging.debug(f"NB MLE estimates: r = {r:.4f}, p = {p:.4f}")
            dist = sps.nbinom(r, p)
            self.r = r
            self.p = p

        return np.median(depths), dist

    def _fit_nbinom_mle(
        self,
        depths: ArrayLike
    ) -> Tuple[float, float]:
        """Fit Negative Binomial(r, p) parameters by maximum likelihood.

        Uses a reparametrisation (log r, logit p) so that L-BFGS-B optimises
        over an unconstrained space, guaranteeing r > 0 and 0 < p < 1
        regardless of the data variance. The optimiser starts from the
        method-of-moments estimates, clamped to valid values.

        Parameters
        ----------
        depths : array-like
            Observed depths of coverage.

        Returns
        -------
        tuple of float
            ``(r, p)``, in the parametrisation of :data:`scipy.stats.nbinom`.
            If the optimiser does not converge, logs a warning and returns the
            best values found.
        """
        depths = np.asarray(depths, dtype=float)

        def neg_log_likelihood(params: np.ndarray) -> float:
            r = np.exp(params[0])
            p = 1.0 / (1.0 + np.exp(-params[1]))
            ll = (
                gammaln(depths + r) - gammaln(r)
                + r * np.log(p) + depths * np.log1p(-p)
            ).sum()
            return -ll

        # Initialise from MoM, clamped to a valid range
        mean = float(np.mean(depths))
        var  = float(np.var(depths))
        r0   = max(mean ** 2 / max(var - mean, mean * 0.01), 1e-3)
        p0   = np.clip(mean / max(var, mean + 1e-6), 1e-6, 1.0 - 1e-6)

        result = minimize(
            neg_log_likelihood,
            x0 = [np.log(r0), np.log(p0 / (1.0 - p0))],
            method = "L-BFGS-B"
        )

        if not result.success:
            logging.warning(
                f"NB MLE optimisation did not fully converge: {result.message}. "
                "Using best iterate found."
            )

        r = float(np.exp(result.x[0]))
        p = float(1.0 / (1.0 + np.exp(-result.x[1])))
        return r, p

    def downsample_vcf_depths(
        self,
        vcf: File,
        query: str,
        gaps: pd.DataFrame,
        n_lines: int = 100000,
    ) -> pd.DataFrame:
        """Read a random sample of VCF records inside the gaps.

        Reads all records in the gaps with ``bcftools view -r``, shuffles them
        with a generator seeded with :attr:`random_state`, and keeps the first
        ``n_lines``.

        Parameters
        ----------
        vcf : File
            Pilon VCF file, bgzip-compressed and indexed.
        query : str
            Contig of the target strain.
        gaps : pandas.DataFrame
            Regions to read, as in :meth:`fit`.
        n_lines : int, optional
            Maximum number of records returned. Defaults to 100000.

        Returns
        -------
        pandas.DataFrame
            The sampled records, without header and with integer column names
            (column 7 is INFO).

        Raises
        ------
        ValueError
            If ``gaps`` is empty.
        RuntimeError
            If bcftools fails.
        """

        gaps = gaps.reset_index()

        if not len(gaps):
            raise ValueError(
                f"Found no gaps. Cannot estimate the query depth of coverage."
            )

        # Create a string for the bcftools view region option
        region = ",".join(
            [
                query + ":" + str(x.start) + "-" + str(
                    x.end
                    if x.end != -1
                    else ""
                )
                for _, x in gaps.iterrows()
            ]
        )

        # Read all records in the gaps
        view_cmd = ["bcftools", "view", "-H", str(vcf), "-r", region]

        logging.debug(
            f"Downsampling {str(vcf)} with the command \"{' '.join(view_cmd)}\"..."
        )

        view = subprocess.Popen(
            view_cmd,
            stdout = subprocess.PIPE,
            stderr = subprocess.PIPE,
            text = True
        )

        view_out, view_errors = view.communicate()

        # bcftools also writes warnings to stderr (e.g. newer versions warn
        # that Pilon declares MQ as Integer), so only the exit code tells if
        # reading failed
        if view.returncode != 0:
            raise RuntimeError(
                f"Reading {str(vcf)} failed. Command: {' '.join(view_cmd)}. Reason: {view_errors}."
            )
        if view_errors:
            logging.warning(f"bcftools: {view_errors.strip()}")

        # Pick n_lines at random, with a seeded generator for reproducibility
        lines = view_out.splitlines()
        random.Random(self.random_state).shuffle(lines)

        lines = lines[:n_lines]

        # Read output as a DataFrame
        return pd.read_table(
            io.StringIO("\n".join(lines)),
            comment="#",
            sep="\t",
            header=None
        )
