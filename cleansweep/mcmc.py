"""Scoring of candidate variants from their allele depths.

Contains :class:`BaseCountFilter`, which decides whether the target strain
carries the alternate allele at a site by comparing the reference and alternate
allele depths with the depth of coverage expected for the target strain.
"""
from typing import Literal, Union
import numpy as np
import pymc as pm
from pymc.exceptions import SamplingError
from dataclasses import dataclass
import pandas as pd
import pytensor.tensor as pt
import logging
import pytensor
import platform
from warnings import warn
from scipy.stats import rv_discrete

# Fix compiler stuff for pymc
if platform.system() == "Darwin":
    pytensor.config.cxx = '/usr/bin/clang++'

@dataclass
class BaseCountFilter:
    """Scores candidate variants by comparing their allele depths.

    The depth of coverage of the target strain is modelled as a Negative
    Binomial distribution with mean equal to the estimated depth of coverage. At
    each site, the score is the log-likelihood ratio

    ``log P(alternate allele depth) - log P(reference allele depth)``

    under that distribution. A positive score means the alternate allele depth
    looks more like the depth of the target strain than the reference allele
    depth does. Sites whose alternate allele depth falls outside the central
    ``power`` interval of the distribution get a score of -1.

    Two methods fit the dispersion of the Negative Binomial distribution:

    - ``"fast"`` (:meth:`fit_fast`) uses a distribution already fitted to sites
      unique to the target strain (see
      :class:`cleansweep.coverage.CoverageEstimator`);
    - ``"mixture"`` (:meth:`fit_mcmc`) fits a Bayesian mixture model to the
      alternate allele depths of the candidate sites with MCMC sampling (PyMC).

    Parameters
    ----------
    chains : int, optional
        Number of MCMC chains. Defaults to 5.
    draws : int, optional
        Number of MCMC draws per chain, after burn-in. Defaults to 100000.
    burn_in : int, optional
        Number of burn-in (tuning) draws per chain. Defaults to 1000.
    random_state : int, optional
        Random seed for downsampling and MCMC sampling. Defaults to 23.
    power : float, optional
        Width of the central interval of the depth of coverage distribution in
        which the alternate allele depth must fall (e.g. 0.95 keeps the
        2.5%-97.5% range). Defaults to 0.95.
    threads : int or None, optional
        Number of chains sampled in parallel. Defaults to 5.
    engine : str, optional
        NUTS sampler used by PyMC: ``"pymc"``, ``"numpyro"`` or ``"nutpie"``
        (the last two need extra packages). Defaults to ``"pymc"``.
    overdispersion_bias : int, optional
        Value of both parameters of the Beta prior on the scaled overdispersion.
        Larger values pull the overdispersion towards the middle of its range.
        Defaults to 1 (uniform prior).
    max_overdispersion : float, optional
        Upper limit of the scaled overdispersion, between 0.5 and 1. The scaled
        overdispersion is clipped to ``[1 - max_overdispersion,
        max_overdispersion]`` during sampling. Defaults to 0.7.

    Attributes
    ----------
    prob : pandas.Series
        Score of each site, from the last call to :meth:`fit`.
    sampling_results : arviz.InferenceData
        MCMC samples (``"mixture"`` method only).
    dist_params : dict
        Posterior means of ``query_overdispersion`` (converted to the Negative
        Binomial ``alpha`` parameter) and ``alt_prob`` (the fraction of sites
        where the target strain carries the alternate allele). ``"mixture"``
        method only.
    """

    chains: int = 5
    draws: int = 100000
    burn_in: int = 1000
    random_state: int = 23
    power: float = 0.95
    threads: Union[int, None] = 5
    engine: str = "pymc"
    overdispersion_bias: int = 1
    max_overdispersion: float = 0.7

    def __post_init__(self):

        # Values below 0.5 would make the clipping range empty
        if not 0.5 <= self.max_overdispersion <= 1:
            raise ValueError(
                f"max_overdispersion must be between 0.5 and 1. Got {self.max_overdispersion}."
            )

        # Convert power to quantiles
        self.__quantiles = (
            (1 - self.power)/2,
            (1 + self.power)/2
        )

    def fit_mcmc(
        self,
        vcf: pd.DataFrame,
        query_coverage_estimate: float,
        downsampling: Union[int, float] = 1.0,
    ) -> pd.Series:
        """Fit the mixture model with MCMC and score all sites.

        The model, fitted to a random subset of sites:

        - ``alt_prob ~ Beta(1, 1)`` is the fraction of sites where the target
          strain carries the alternate allele;
        - ``alleles[i] ~ Bernoulli(alt_prob)`` says whether it does at site
          ``i``;
        - ``query_overdispersion ~ Beta(overdispersion_bias,
          overdispersion_bias)`` is clipped to ``[1 - max_overdispersion,
          max_overdispersion]`` and converted to the Negative Binomial ``alpha``
          parameter as ``coverage * 10 ** (3 * query_overdispersion - 1.5)``;
        - if ``alleles[i]`` is 1, the alternate allele depth follows a Negative
          Binomial distribution with mean ``coverage`` and that ``alpha``;
          otherwise it follows a uniform distribution between 0 and the largest
          allele depth plus 5 (reads from background strains).

        After sampling, the posterior means of ``query_overdispersion`` and
        ``alt_prob`` are stored in :attr:`dist_params` and every site in ``vcf``
        is scored with :meth:`get_posterior`.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Candidate sites with ``alt_bc`` and ``ref_bc`` columns. Missing values
            are replaced by 0, with a warning.
        query_coverage_estimate : float
            Estimated depth of coverage of the target strain.
        downsampling : int or float, optional
            Number of sites used to fit the model. Values up to 1 are a fraction
            of the sites. Defaults to 1.0 (all sites).

        Returns
        -------
        pandas.Series
            Score of each site, with the index of ``vcf``.

        Raises
        ------
        pymc.exceptions.SamplingError
            If sampling fails. The model and observed data are printed first.
        """

        logging.debug(
            "Estimating the overdispersion for the depth of coverage of the query strain."
        )

        logging.info(
            f"Downsampling the input VCF to {downsampling} entries..."
        )

        # Make sure there are no NaNs in alt_bc and ref_bc
        n_alt_bc_nan = vcf.alt_bc.isna().sum()
        if n_alt_bc_nan:
            warn(f"Found {n_alt_bc_nan} sites with missing alt allele depth. Replaced with 0.")
            vcf = vcf.assign(
                alt_bc = vcf.alt_bc.fillna(0)
            )

        n_ref_bc_nan = vcf.ref_bc.isna().sum()
        if n_ref_bc_nan:
            warn(f"Found {n_ref_bc_nan} sites with missing ref allele depth. Replaced with 0.")
            vcf = vcf.assign(
                ref_bc = vcf.ref_bc.fillna(0)
            )

        # NOTE: pyMC fails with macOS silicon chips due to using a wrong path to clang++. May need to set
        # pytensor.config.cxx = '/usr/bin/clang++'

        # Downsample the VCF file
        vcf_fit = self.__downsample_vcf(
            vcf,
            n_lines = downsampling
        )

        coordinates = self.__get_coordinates()

        with pm.Model(coords=coordinates) as model:

            model.add_coord(
                "sites",
                vcf_fit.index.to_list(),
                mutable=True
            )

            # Wrap alt allele base counts on a MutableData object to allow
            # for predictive posterior checks
            alt = pm.MutableData(
                "alt",
                vcf_fit.alt_bc.values,
                dims = "sites"
            )

            # Probability of the query strain having the alternate allele
            alt_prob = pm.Beta(
                "alt_prob",
                alpha = 1,
                beta = 1,
                initval = "prior"
            )

            # Indicates if the query strain has the alt allele (1) or the
            # ref allele (0)
            alleles = pm.Bernoulli(
                "alleles",
                p = alt_prob,
                dims = "sites",
                initval = "prior"
            )

            # Models the overdispersion for the depth of coverage of the
            # query strain. Strong prior around 0.5 (approximates a Poisson
            # distribution). Use a normal distribution as prior as using a
            # Beta distribution leads to inf likelihood (although it should
            # not)

            query_overdispersion = pm.Beta(
                "query_overdispersion",
                alpha = self.overdispersion_bias,
                beta = self.overdispersion_bias,
                initval = 0.5
            )

            # Clip to max overdispersion
            query_overdispersion = pm.math.clip(
                query_overdispersion,
                1 - self.max_overdispersion,
                self.max_overdispersion
            )

            # Transform overdispersion
            query_overdispersion = query_overdispersion * 3 - 1.5
            query_overdispersion = query_coverage_estimate * (10**query_overdispersion)

            # Model the depth of coverage at each position in the query
            # strain as a Negative Binomial distribution
            query = pm.NegativeBinomial.dist(
                mu = query_coverage_estimate,
                alpha = query_overdispersion
            )

            # Model the background allele depth as a uniform distribution
            # Add a 5 bp pad to ensure the likelihood does not explode
            max_bc = np.maximum(
                vcf.alt_bc.max(),
                vcf.ref_bc.max()
            ) + 5

            if pd.isna(max_bc):
                max_bc = int(query_coverage_estimate*100)
                warn(f"Got a NaN maximum allele depth. Max ALT depth: {vcf.alt_bc.max()}; \
Max REF depth: {vcf.ref_bc.max()}. Setting to {max_bc}.")

            background = pm.Categorical.dist(
                p = np.ones(max_bc) / max_bc,
            )

            # Define the likelihood as a mixture, with weights given by the
            # alleles assigned to the query strain
            likelihood = pm.Mixture(
                "likelihood",
                w = pm.math.switch(
                    alleles[:,np.newaxis],
                    pt.as_tensor(
                        [[1,0]]*len(vcf_fit)
                    ),
                    pt.as_tensor(
                        [[0,1]]*len(vcf_fit)
                    )
                ),
                comp_dists = [query, background],
                observed = alt
            )

            # MCMC sampling
            logging.info(
                f"Starting MCMC sampling with {self.chains} chains, {self.draws} draws, {self.burn_in} \
burn-in draws, and {self.threads} threads. Random seed: {self.random_state}. Sampler: {self.engine}."
            )

            try:
                self.sampling_results = pm.sample(
                    chains=self.chains,
                    draws=self.draws,
                    random_seed=self.random_state,
                    tune=self.burn_in,
                    cores=self.threads,
                    nuts_sampler=self.engine,
                    initvals = {
                        "query_overdispersion": 0.5
                    }
                )

            except SamplingError as e:

                print(
                    model.debug(
                        verbose = True
                    )
                )

                print(
                    "Observed data:\n",
                    vcf_fit.alt_bc.values
                )

                raise e

            # Transform dispersion
            self.dist_params = self.__get_distribution_params(self.sampling_results)

            self.dist_params["query_overdispersion"] = query_coverage_estimate * (
                10**(
                    self.dist_params["query_overdispersion"] * 3 - 1.5
                )
            )

            # Predict for the full data
            logging.debug(
                "Getting the MAP estimator for all data..."
            )
            alt_p = self.get_posterior(
                vcf,
                self.sampling_results,
                query_coverage_estimate,
            )

        return alt_p

    def get_ll_ratio(
        self,
        observed: pd.DataFrame,
        sampling_results,
        query_coverage_estimate: float
    ) -> pd.Series:
        """Compute the log-likelihood ratio of alternate versus reference allele depths.

        Uses a Negative Binomial distribution with mean
        ``query_coverage_estimate`` and the ``alpha`` stored in
        :attr:`dist_params`. Infinite and missing log-likelihoods are replaced by
        0 (positive infinity) or -100 (otherwise).

        Parameters
        ----------
        observed : pandas.DataFrame
            Sites with ``alt_bc`` and ``ref_bc`` columns.
        sampling_results : arviz.InferenceData
            Not used; kept for compatibility.
        query_coverage_estimate : float
            Estimated depth of coverage of the target strain.

        Returns
        -------
        pandas.Series
            ``log P(alt_bc) - log P(ref_bc)`` for each site, with the index of
            ``observed``.
        """

        # Build base count distributions for true and false variants based on the MCMC results
        dist_query = pm.NegativeBinomial.dist(
            mu = query_coverage_estimate,
            alpha = self.dist_params["query_overdispersion"]
        )

        # Likelihood given alt allele depths
        logp_alt = np.nan_to_num(
            pm.logp(
                dist_query,
                observed["alt_bc"].values
            ).eval(),
            nan = -100,
            posinf = 0,
            neginf = -100
        )

        # Likelihood given reference allele depths
        logp_ref = np.nan_to_num(
            pm.logp(
                dist_query,
                observed["ref_bc"].values
            ).eval(),
            nan = -100,
            posinf = 0,
            neginf = -100
        )

        return pd.Series(
            logp_alt - logp_ref,
            index = observed.index
        )

    def query_cdf(
        self,
        observed: pd.DataFrame,
        sampling_results,
        query_coverage_estimate: float,
        column: str
    ) -> pd.Series:
        """Compute the cumulative probability of allele depths under the target depth distribution.

        Parameters
        ----------
        observed : pandas.DataFrame
            Sites with a column of allele depths.
        sampling_results : arviz.InferenceData
            Not used; kept for compatibility.
        query_coverage_estimate : float
            Estimated depth of coverage of the target strain.
        column : str
            Column of ``observed`` with the allele depths (e.g. ``"alt_bc"``).

        Returns
        -------
        pandas.Series
            ``P(depth <= observed depth)`` for each site, with the index of
            ``observed``.
        """

        # Build base count distributions for query alleles based on the MCMC results

        # Get the CDF for each reference allele base count
        dist_query = pm.NegativeBinomial.dist(
            mu = query_coverage_estimate,
            alpha = self.dist_params["query_overdispersion"]
        )
        query_cdf = np.exp(
            np.maximum(
                pm.logcdf(
                    dist_query,
                    observed[column].values
                ).eval(),
                -1e6
            )
        )

        return pd.Series(
            query_cdf,
            index = observed.index
        )

    def get_posterior(
        self,
        observed: pd.DataFrame,
        sampling_results,
        query_coverage_estimate: float,
    ) -> pd.Series:
        """Score sites with the fitted mixture model.

        The score is the log-likelihood ratio from :meth:`get_ll_ratio`, set to
        -1 for sites whose alternate allele depth falls outside the central
        ``power`` interval of the target depth distribution.

        Parameters
        ----------
        observed : pandas.DataFrame
            Sites with ``alt_bc`` and ``ref_bc`` columns.
        sampling_results : arviz.InferenceData
            MCMC samples (passed on, but not used).
        query_coverage_estimate : float
            Estimated depth of coverage of the target strain.

        Returns
        -------
        pandas.Series
            Score of each site, with the index of ``observed``.
        """

        ll_ratio = self.get_ll_ratio(
            observed = observed,
            sampling_results = sampling_results,
            query_coverage_estimate = query_coverage_estimate
        )

        # Check which sites originate from the distribution
        # (p > left_quantile and p < right_quantile)
        alternate_cdf = self.query_cdf(
            observed,
            sampling_results,
            query_coverage_estimate,
            "alt_bc"
        )

        # NOTE: May want to check only if <95%
        alt_evidence = (
            alternate_cdf.gt(self.__quantiles[0]) & \
            alternate_cdf.lt(self.__quantiles[1])
        )

        # Exclude sites with an alt allele depth not originating from the
        # distribution of depths of coverage for the query strain
        ll_ratio[~alt_evidence] = -1

        return ll_ratio

    def __get_distribution_params(
        self,
        sampling_results
    ) -> dict:
        """Return the posterior means of the model parameters.

        Parameters
        ----------
        sampling_results : arviz.InferenceData
            MCMC samples.

        Returns
        -------
        dict
            Posterior means of ``query_overdispersion`` (on the 0-1 scale, after
            clipping to ``[1 - max_overdispersion, max_overdispersion]``, as
            in the model) and ``alt_prob``.
        """

        posterior = sampling_results["posterior"]

        # The model only uses the overdispersion after clipping, so average
        # the clipped samples
        query_overdispersion = posterior["query_overdispersion"].clip(
            1 - self.max_overdispersion,
            self.max_overdispersion
        )

        return {
            "query_overdispersion": float(
                query_overdispersion.mean(dim=["chain", "draw"])
            ),
            "alt_prob": float(
                posterior["alt_prob"].mean(dim=["chain", "draw"])
            )
        }

    def fit_fast(
        self,
        vcf: pd.DataFrame,
        distribution: rv_discrete
    ) -> pd.Series:
        """Score sites with a depth of coverage distribution fitted beforehand.

        The score is ``log P(alt_bc) - log P(ref_bc)`` under ``distribution``
        (infinite or missing log-probabilities are replaced by +/-1e10), set to
        -1 for sites whose alternate allele depth falls outside the central
        ``power`` interval of ``distribution``.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Sites with ``alt_bc`` and ``ref_bc`` columns.
        distribution : scipy.stats.rv_discrete
            Frozen distribution of the depth of coverage of the target strain
            (e.g. from :class:`cleansweep.coverage.CoverageEstimator`).

        Returns
        -------
        pandas.Series
            Score of each site, with the index of ``vcf``.
        """

        # Compute the likelihood ratio between alt and reference alleles
        alt_logp = np.nan_to_num(
            distribution.logpmf(vcf.alt_bc),
            nan = -1e10,
            neginf = -1e10,
            posinf = 1e10
        )

        ref_logp = np.nan_to_num(
            distribution.logpmf(vcf.ref_bc),
            nan = -1e10,
            neginf = -1e10,
            posinf = 1e10
        )

        ll_ratio = pd.Series(
            alt_logp - ref_logp,
            index = vcf.index,
            name = "ll_ratio"
        )

        # Exclude outlying alt allele depths
        alternate_cdf = pd.Series(
            distribution.cdf(vcf.alt_bc),
            name = "cdf",
            index = vcf.index
        )

        alt_evidence = (
            alternate_cdf.gt(self.__quantiles[0]) & \
            alternate_cdf.lt(self.__quantiles[1])
        )

        ll_ratio[~alt_evidence] = -1

        return ll_ratio

    def fit(
        self,
        vcf: pd.DataFrame,
        query_coverage_estimate: float,
        downsampling: Union[int, float] = 1.0,
        method: Literal["mixture", "fast"] = "mixture",
        distribution: Union[rv_discrete, None] = None
    ) -> pd.Series:
        """Score sites with the chosen method.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Sites with ``alt_bc`` and ``ref_bc`` columns.
        query_coverage_estimate : float
            Estimated depth of coverage of the target strain (``"mixture"``
            method only).
        downsampling : int or float, optional
            Number (or fraction, if at most 1) of sites used to fit the mixture
            model. Defaults to 1.0.
        method : {"mixture", "fast"}, optional
            ``"mixture"`` runs :meth:`fit_mcmc`; ``"fast"`` runs
            :meth:`fit_fast`. Defaults to ``"mixture"``.
        distribution : scipy.stats.rv_discrete or None, optional
            Depth of coverage distribution, required by the ``"fast"`` method.
            Defaults to None.

        Returns
        -------
        pandas.Series
            Score of each site, also stored in :attr:`prob`. Sites with a score
            of at least 0 are considered present in the target strain.

        Raises
        ------
        ValueError
            If ``method`` is unknown, or is ``"fast"`` without a
            ``distribution``.
        """

        logging.debug(f"Using method \"{method}\" in BaseCountFilter.fit().")

        if method == "fast":

            if distribution is None:

                msg = f"Method was set to \"fast\" but no distribution was provided."
                logging.error(msg)
                raise ValueError(msg)

        # Probability of the query having the alternate allele, given the alternate
        # and reference allele base counts
        if method == "mixture":
            # Use MCMC sampling to fit a Negative Binomial distribution to
            # possible variants

            self.prob = self.fit_mcmc(
                vcf,
                query_coverage_estimate = query_coverage_estimate,
                downsampling = downsampling
            )

            logging.info(
                f"Estimated parameters for the distribution of depths of coverage for \
the query strain and alleles in the query strain: \
{'; '.join([k+': '+str(v) for k,v in self.dist_params.items()])}."
            )

        elif method == "fast":
            # Compute the likelihood ratio for alternate and reference allele depths,
            # given a distribution fitted from unaligned regions in the target strain

            self.prob = self.fit_fast(
                vcf = vcf,
                distribution = distribution
            )

        else:

            msg = f"Got unknown method \"{method}\". Must be one of \"mixture\" or \"fast\"."
            logging.error(msg)
            raise ValueError(msg)

        return self.prob

    def __get_coordinates(
        self,
    ) -> dict:
        """Return the named coordinates of the PyMC model.

        Returns
        -------
        dict
            ``{"alleles": ["ref", "alt"]}``.
        """

        return {
            "alleles": ["ref", "alt"]
        }

    def __downsample_vcf(
        self,
        vcf: pd.DataFrame,
        n_lines: Union[int, float]
    ) -> pd.DataFrame:
        """Pick a random subset of sites, without replacement.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Sites to sample from.
        n_lines : int or float
            Number of sites to keep. Values up to 1 are a fraction of the
            sites. Capped at the number of sites.

        Returns
        -------
        pandas.DataFrame
            The sampled sites, picked with :attr:`random_state` as seed.
        """

        if n_lines <= 1:
            n_lines = int(len(vcf) * n_lines)
        n_lines_ = np.minimum(
            len(vcf),
            int(n_lines)
        )

        return vcf.sample(
            n_lines_,
            replace = False,
            random_state = self.random_state
        )
