"""
The model at candidates without nearby markers: is the alt allele the target's?

Without SNP markers within the window, reads cannot be assigned to strains. A candidate is
then decided from its allele depths alone, under two hypotheses:

- "target": the target carries the alt allele. The alt reads are the target's, so the alt
  depth follows the negative binomial (NB) of the target's depth of coverage. The ref reads
  come from background strains, so the ref depth follows the depth of background alleles.
- "background": the target carries the ref allele, and the alt reads come from background
  strains.

The depth of background alleles is a kernel density estimate (KDE) of the alt depths at marker
sites, where the target carries the reference allele, so their alt reads are background reads:

    log L(target)     = log NB(alt depth) + log KDE(ref depth)
    log L(background) = log NB(ref depth) + log KDE(alt depth)

The NB gives a probability and the KDE a density; each hypothesis uses one of each, so the two
are comparable. A hypothesis is ruled out if the depth it gives the target is below the
``cutoff_quantile`` quantile of the NB.

When prepare was run with the target reference only, there are no background strains with a
reference and no marker sites, and the KDE term is left out of both hypotheses:

    log L(target) = log NB(alt depth),   log L(background) = log NB(ref depth).

The prior probability π of the "target" hypothesis is estimated from all candidates without
markers of the sample with an EM algorithm (:func:`fit_target_prior`). The depths are the
filtered depths (the reads the estimator would use, see
:func:`cleansweep.reads.filtered_base_counts`), so that they are on the same scale as the NB
and the KDE.
"""

from dataclasses import dataclass
from typing import Optional, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps

from cleansweep.linkage import BASES


@dataclass
class DepthModel:
    """
    The two distributions of the model: the target's depth of coverage (NB) and the depth of
    background alleles (KDE).

    Parameters
    ----------
    coverage_r, coverage_p : float
        The NB of the target's depth of coverage (``scipy.stats.nbinom``'s n and p).
    background_kde : scipy.stats.gaussian_kde or None
        KDE of the depth of background alleles. None leaves the KDE term out of both
        hypotheses (prepare without background references).
    cutoff_quantile : float
        A hypothesis is ruled out if the depth it gives the target is below this quantile of
        the NB. 0 rules nothing out. Defaults to 0.1.
    """

    coverage_r: float
    coverage_p: float
    background_kde: Optional[sps.gaussian_kde] = None
    cutoff_quantile: float = 0.1

    @property
    def min_target_depth(self) -> float:
        """The depth cut-off, NB.ppf(cutoff_quantile)."""
        return float(sps.nbinom(n=self.coverage_r, p=self.coverage_p).ppf(self.cutoff_quantile))

    def log_likelihoods(
        self,
        ref_depths: Sequence[float],
        alt_depths: Sequence[float],
    ) -> pd.DataFrame:
        """
        Log-likelihood of allele depths under the "target" and "background" hypotheses.

        Parameters
        ----------
        ref_depths : sequence of float
            Reads with the ref allele at each candidate (NaN if unknown).
        alt_depths : sequence of float
            Reads with the alt allele (NaN if unknown), in the same order.

        Returns
        -------
        pandas.DataFrame
            Columns ``target`` and ``background``, one row per candidate (indexed like
            ``ref_depths`` if it is a Series). A ruled-out hypothesis is -inf. Both are NaN
            where a depth is unknown.
        """
        ref_depths_array = np.asarray(ref_depths, dtype=float)
        alt_depths_array = np.asarray(alt_depths, dtype=float)

        # Unknown depths are set to zero for the computation, and their results set to NaN
        is_missing = np.isnan(ref_depths_array) | np.isnan(alt_depths_array)
        ref = np.where(is_missing, 0.0, ref_depths_array)
        alt = np.where(is_missing, 0.0, alt_depths_array)

        target_nb = sps.nbinom(n=self.coverage_r, p=self.coverage_p)
        index = ref_depths.index if isinstance(ref_depths, pd.Series) else None
        if self.background_kde is not None:
            log_lik = pd.DataFrame({
                "target": target_nb.logpmf(alt) + self.background_kde.logpdf(ref),
                "background": self.background_kde.logpdf(alt) + target_nb.logpmf(ref),
            }, index=index)
        else:
            # Target reference only: no distribution of background allele depths
            log_lik = pd.DataFrame({
                "target": target_nb.logpmf(alt),
                "background": target_nb.logpmf(ref),
            }, index=index)

        # Rule out the hypotheses that give the target too few reads
        min_target_depth = target_nb.ppf(self.cutoff_quantile)
        log_lik.loc[alt < min_target_depth, "target"] = -np.inf
        log_lik.loc[ref < min_target_depth, "background"] = -np.inf

        log_lik.loc[is_missing, :] = np.nan

        return log_lik


def fit_background_kde(background_depths: Sequence[float]) -> sps.gaussian_kde:
    """
    Fit the KDE of the depth of background alleles.

    Parameters
    ----------
    background_depths : sequence of float
        Depths of alleles carried by background strains only (the filtered alt depths at
        marker sites).

    Returns
    -------
    scipy.stats.gaussian_kde
        Gaussian KDE with Scott's bandwidth.

    Raises
    ------
    ValueError
        If there are fewer than two depths, or they are all equal (the bandwidth would be 0).
    """
    depths = np.asarray(background_depths, dtype=float)
    depths = depths[~np.isnan(depths)]
    if len(depths) < 2:
        raise ValueError(f"The depth of background alleles needs at least 2 sites, got "
                         f"{len(depths)}.")
    if np.all(depths == depths[0]):
        raise ValueError("Every background site has the same alt depth, so its distribution "
                         "cannot be estimated.")
    return sps.gaussian_kde(depths)


def target_posterior(log_lik_target, log_lik_background, prior: float):
    """
    Posterior probability that a candidate without markers is a variant of the target:

        P(target | depths) = π L(target) / (π L(target) + (1 - π) L(background)),

    computed in log space, because the likelihoods can be tiny.

    Parameters
    ----------
    log_lik_target : float, numpy.ndarray or pandas.Series
        Log-likelihood under "target".
    log_lik_background : float, numpy.ndarray or pandas.Series
        Log-likelihood under "background", in the same form.
    prior : float
        π.

    Returns
    -------
    float, numpy.ndarray or pandas.Series
        The posterior, in the same form. NaN where both hypotheses are ruled out or the
        log-likelihoods are NaN.
    """
    # log(0) = -inf when π is 0 or 1, which gives the correct posterior. Where both joint
    # log-probabilities are -inf, the difference below is NaN
    with np.errstate(divide="ignore", invalid="ignore"):
        log_joint_target = np.log(prior) + log_lik_target
        log_joint_background = np.log1p(-prior) + log_lik_background
        return np.exp(log_joint_target - np.logaddexp(log_joint_target, log_joint_background))


@dataclass
class PriorFit:
    """
    Result of :func:`fit_target_prior`.

    Attributes
    ----------
    prior : float
        π, the estimated prior probability of the "target" hypothesis.
    n_used : int
        Candidates used (those with a finite log-likelihood).
    converged : bool
        Whether the EM converged.
    n_iterations : int
        EM iterations run.
    """

    prior: float
    n_used: int
    converged: bool
    n_iterations: int


def fit_target_prior(
    log_likelihoods: pd.DataFrame,
    initial_prior: float = 0.5,
    max_iter: int = 1000,
    tol: float = 1e-8,
) -> PriorFit:
    """
    Estimate π, the prior probability that a candidate without markers is a variant of the
    target, with an EM algorithm.

    Each candidate i has a hidden label, "target" with probability π or "background", and the
    log-likelihood of π is ℓ(π) = Σ_i log[π L_i(target) + (1 - π) L_i(background)].

    - E-step: γ_i = P(target | depths_i) at the current π (:func:`target_posterior`).
    - M-step: π = mean(γ_i).

    ℓ(π) is concave, so the EM reaches the same π from any start in (0, 1). Candidates whose
    log-likelihoods are both non-finite (unknown depths, or both hypotheses ruled out) have
    the same likelihood whatever π, so they are left out.

    Parameters
    ----------
    log_likelihoods : pandas.DataFrame
        Output of :meth:`DepthModel.log_likelihoods` for every candidate without markers.
    initial_prior : float
        Starting π, strictly between 0 and 1. Defaults to 0.5.
    max_iter : int
        Maximum iterations. Defaults to 1000; a warning is raised if the EM has not converged.
    tol : float
        Stop when π changes by less than this. Defaults to 1e-8.

    Returns
    -------
    PriorFit
        π and the details of the fit.

    Raises
    ------
    ValueError
        If ``initial_prior`` is not in (0, 1), or no candidate has a finite log-likelihood.
    """
    if not 0 < initial_prior < 1:
        raise ValueError(f"initial_prior must be between 0 and 1 (excluded), got "
                         f"{initial_prior}.")

    # np.isfinite is False for both NaN and -inf
    is_used = np.isfinite(log_likelihoods).any(axis=1)
    if not is_used.any():
        raise ValueError("No candidate without markers has allele depths that fit either "
                         "hypothesis, so the prior cannot be estimated.")
    log_lik_target = log_likelihoods.target[is_used].to_numpy()
    log_lik_background = log_likelihoods.background[is_used].to_numpy()

    prior = initial_prior
    converged = False
    n_iterations = 0
    for n_iterations in range(1, max_iter + 1):
        # E-step: probability that each candidate is a variant of the target, given π
        posteriors = target_posterior(log_lik_target, log_lik_background, prior)
        # M-step: π is the expected fraction of candidates that are variants of the target
        new_prior = posteriors.mean()
        converged = abs(new_prior - prior) < tol
        prior = new_prior
        if converged:
            break

    if not converged:
        warnings.warn(f"The EM estimating the prior probability of a variant of the target "
                      f"did not converge in {max_iter} iterations (π = {prior:.4g}).")

    return PriorFit(prior=float(prior), n_used=int(is_used.sum()), converged=bool(converged),
                    n_iterations=n_iterations)


def allele_fractions_without_markers(
    ref_allele: str,
    alt_allele: str,
    ref_depth: float,
    alt_depth: float,
    log_lik_target: float,
    log_lik_background: float,
    prior: float,
) -> Optional[pd.DataFrame]:
    """
    Decide from its allele depths whether the target carries the alt or the ref allele of a
    candidate without markers.

    The target carries a single allele under this model, so each allele fraction is 0 or 1.

    Parameters
    ----------
    ref_allele, alt_allele : str
        The candidate's alleles.
    ref_depth, alt_depth : float
        Filtered reads with each allele.
    log_lik_target, log_lik_background : float
        The candidate's log-likelihoods (see :meth:`DepthModel.log_likelihoods`).
    prior : float
        π (see :func:`fit_target_prior`).

    Returns
    -------
    pandas.DataFrame or None
        Indexed by base (A, C, G, T), in the format of
        :func:`cleansweep.linkage.allele_fraction_posterior`:

        - ``count``: the ref and alt depths (0 for the other bases);
        - ``mode``: 1 for the alt if P(target | depths) ≥ 0.5, otherwise for the ref; 0 for
          the other bases;
        - ``mean``: the probability that the target carries the base: P(target | depths) for
          the alt, 1 - P(target | depths) for the ref, 0 for the other bases;
        - ``alpha``, ``lower``, ``upper``: NaN (not applicable).

        None if a depth is unknown or the depths fit neither hypothesis.
    """
    p_target = target_posterior(log_lik_target, log_lik_background, prior)
    if np.isnan(p_target):
        return None

    counts = pd.Series(0.0, index=list(BASES))
    counts[ref_allele] = ref_depth
    counts[alt_allele] = alt_depth

    p_carried = pd.Series(0.0, index=list(BASES))
    p_carried[ref_allele] = 1 - p_target
    p_carried[alt_allele] = p_target

    carried_allele = alt_allele if p_target >= 0.5 else ref_allele
    mode = pd.Series(0.0, index=list(BASES))
    mode[carried_allele] = 1.0

    return pd.DataFrame({
        "count": counts,
        "alpha": np.nan,
        "mode": mode,
        "mean": p_carried,
        "lower": np.nan,
        "upper": np.nan,
    })
