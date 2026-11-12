"""
The model at candidates with nearby markers: which alleles does the target carry?

Marker SNPs tell which strain a read comes from. At a candidate with SNP markers within
±window // 2, every read covering the candidate is assigned to a source:

- each background strain with SNP markers in the window;
- the target strain;
- an "unknown" strain, a background strain without a reference.

The steps (see :class:`cleansweep.estimator.AlleleFractionEstimator`):

1. :func:`strain_log_likelihoods`: the log-likelihood of each read's bases in the window under
   each source.
2. :func:`strain_posteriors`: an EM algorithm estimating the expected reads per source (and,
   jointly, each source's allele fractions at the candidate), and the posterior probability
   that each read comes from each source.
3. :func:`base_counts`: the bases at the candidate of the reads assigned to the target.
4. :func:`allele_fraction_posterior`: allele fractions under a Dirichlet–multinomial model.
5. :func:`depth_check_alleles`: where 2+ alleles are predicted, check that the target's depth
   of coverage supports it.
6. :func:`predict_alleles`: the alleles the target carries.

The target and unknown sources have the reserved labels :data:`TARGET` and :data:`UNKNOWN`;
the background strains keep their names.
"""

from typing import Literal, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sps

#: Label of the target strain among the sources of the reads.
TARGET = "<target>"

#: Label of the unknown strain (a background strain without a reference).
UNKNOWN = "<unknown>"

#: Bases whose allele fractions are estimated.
BASES = ("A", "C", "G", "T")


def strain_log_likelihoods(
    markers: pd.DataFrame,
    pileups: pd.DataFrame,
    unknown_divergence: float,
    exclude_positions: Sequence[int],
) -> pd.DataFrame:
    """
    Log-likelihood of each read under each possible source, from every aligned base of the
    read in the window.

    Model of each source's genome:

    - Target: identical to the reference at every position. P(read base b | target) = 1 - ε
      if b is the reference base R, else ε/3, where ε = 10^(-Q/10) is the base's error
      probability.
    - Background strain s: identical to the reference, except at its own SNP markers, where it
      carries the marker's alt base. Several markers of one strain at one position collapse to
      the first.
    - Unknown strain: differs from the reference at each position independently with
      probability δ (``unknown_divergence``), each other base being equally likely. Summing
      over its possible bases:

          P(b = R) = (1 - δ)(1 - ε) + δ ε / 3
          P(b = a given non-R base) = (1 - δ) ε / 3 + (δ / 3)(1 - ε) + 2 (δ / 3)(ε / 3)

    Indel markers are ignored: their positions are treated as ordinary reference positions.

    The excluded positions are left out of the likelihoods. The target is modelled as
    identical to its reference, so a target read carrying a variant of the target (the
    candidate itself, or another called variant nearby) would otherwise look like a
    background read.

    Parameters
    ----------
    markers : pandas.DataFrame
        SNP markers in the window, indexed by 1-based position, with columns ``alt`` and
        ``background_strain`` (e.g., :meth:`cleansweep.markers.MarkerIndex.nearby_snp_markers`).
    pileups : pandas.DataFrame
        The reads' bases, indexed by (read, position), with columns ``base``, ``ref_base`` and
        ``quality`` (the error probability; see :func:`cleansweep.reads.get_window_alignments`).
    unknown_divergence : float
        δ, the per-site probability that the unknown strain differs from the reference.
    exclude_positions : sequence of int
        1-based positions left out.

    Returns
    -------
    pandas.DataFrame
        Reads as rows (sorted by read name) and sources as columns: the background strains (in
        order of first appearance in ``markers``), :data:`TARGET` and :data:`UNKNOWN`.
    """
    # Only SNP markers (indel markers have "." as ref or alt). A strain with indel markers only
    # would have the same likelihood as the target for every read
    snp_markers = markers[(markers.ref != ".") & (markers.alt != ".")]
    background_strains = list(snp_markers.background_strain.unique())

    # Leave out the excluded positions
    is_excluded = pileups.index.get_level_values("position").isin(exclude_positions)
    pileups = pileups[~is_excluded]

    positions = pileups.index.get_level_values("position")
    read_bases = pileups["base"]
    ref_bases = pileups["ref_base"]
    error_p = pileups["quality"].astype(float)

    def site_logp_known_genome(expected_bases: pd.Series) -> pd.Series:
        """Per-site log P(read base | the source's base there is expected_bases)."""
        # The read shows the true base with probability 1 - ε, and each of the other three
        # bases with probability ε/3
        return np.log((1 - error_p).where(read_bases.eq(expected_bases), error_p / 3))

    site_logp = {}

    # Background strains: reference base everywhere, except at this strain's markers
    for strain in background_strains:
        # Position -> alt base, from this strain's markers only. Several rows for the same
        # strain and position (e.g., overlapping nucmer alignments) collapse to the first
        strain_alts = snp_markers[snp_markers.background_strain == strain] \
            .groupby(level=0).alt.first()
        expected = pd.Series(positions.map(strain_alts), index=pileups.index).fillna(ref_bases)
        site_logp[strain] = site_logp_known_genome(expected)

    # Target strain: reference base everywhere
    site_logp[TARGET] = site_logp_known_genome(ref_bases)

    # Unknown strain
    delta = unknown_divergence
    p_match = (1 - delta) * (1 - error_p) + delta * error_p / 3
    p_mismatch = (1 - delta) * error_p / 3 + delta * (1 - error_p) / 3 + 2 * delta * error_p / 9
    site_logp[UNKNOWN] = np.log(p_match.where(read_bases.eq(ref_bases), p_mismatch))

    # A read's log-likelihood is the sum of its per-site log-likelihoods
    return pd.DataFrame(site_logp).groupby(level="read").sum()


def strain_posteriors(
    log_likelihoods: pd.DataFrame,
    coverage_r: Optional[float] = None,
    coverage_p: Optional[float] = None,
    var_bases: Optional[pd.DataFrame] = None,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Estimate the expected reads from each source (λ) with an EM algorithm, and the posterior
    probability that each read comes from each source.

    Model: each source s contributes a Poisson(λ_s) number of reads, so a read comes from s
    with probability λ_s / Σ_k λ_k. The target's depth of coverage follows a negative binomial
    NB(r, p), which is the same as

        λ_target ~ Gamma(shape = r, rate = β), β = p / (1 - p),
        target reads | λ_target ~ Poisson(λ_target).

    The EM maximizes the log-likelihood of the reads plus the log-density of λ_target:

        Σ_reads log Σ_s λ_s L(read | s) - Σ_s λ_s + (r - 1) log λ_target - β λ_target.

    - E-step: P(s | read) = λ_s L(read | s) / Σ_k λ_k L(read | k), in log space.
    - M-step, with n_s = Σ_reads P(s | read): λ_s = n_s for the background and unknown sources,
      and λ_target = (1 - p) · max(n_target + r - 1, 0). This is a weighted average of the
      reads (weight 1 - p) and the mode of the NB, (r - 1)(1 - p) / p (weight p). Without the
      NB, λ_target = n_target.

    Joint EM (if ``var_bases`` is given): the likelihoods leave the candidate out, so a read
    that matches the reference everywhere else fits the target and the unknown strain almost
    equally, whatever its base at the candidate. In the joint EM, each source also has its own
    allele fractions θ_s over A, C, G, T at the candidate, and a read's likelihood under s is
    multiplied by Σ_k θ_s(k) P(base | k), with P(base | k) = 1 - ε if the base is k, else ε/3.
    The M-step sets θ_s to the base fractions of the reads, weighted by P(s | read), plus a
    pseudo-count of 0.001 per base. θ starts at the base fractions of the whole column, so the
    first E-step is the same as without the joint EM. Reads with a base other than A, C, G or T
    are equally likely under every θ and do not count toward θ.

    Start: λ_s = reads / sources. Stop when no source's λ_s / Σ λ (and, in the joint EM, no
    θ_s(k)) changes by more than ``tol``, or after ``max_iter`` iterations.

    Parameters
    ----------
    log_likelihoods : pandas.DataFrame
        Output of :func:`strain_log_likelihoods` (reads as rows, sources as columns,
        including :data:`TARGET`).
    coverage_r, coverage_p : float, optional
        The NB of the target's depth of coverage (``scipy.stats.nbinom``'s n and p). Given
        together, or not at all (no coverage term).
    var_bases : pandas.DataFrame, optional
        Bases at the candidate, indexed by read (every read of ``log_likelihoods``), with
        columns ``base`` and ``quality`` (the error probability). If given, run the joint EM.
    max_iter : int
        Maximum EM iterations. Defaults to 1000.
    tol : float
        Convergence tolerance. Defaults to 1e-6.

    Returns
    -------
    tuple
        (posteriors, expected_reads): the per-read posterior probability of each source (rows
        sum to 1), and the expected reads from each source (λ).
    """
    from scipy.special import logsumexp

    # The EM runs on numpy arrays (reads as rows, sources as columns), which is much faster
    # than on DataFrames. The sources keep the order of the columns
    sources = log_likelihoods.columns
    log_lik = log_likelihoods.to_numpy(dtype=float)
    target_column = sources.get_loc(TARGET)

    # Start with every source expected to contribute the same number of reads
    n_reads, n_sources = log_lik.shape
    expected_reads = np.full(n_sources, n_reads / n_sources)

    # Joint EM: P(observed base | true base k) for each read (rows) and base k (columns: A, C,
    # G, T), and each source's allele fractions at the candidate (rows: sources)
    joint = var_bases is not None
    if joint:
        bases = var_bases.reindex(log_likelihoods.index)
        base_codes = bases["base"].map({"A": 0, "C": 1, "G": 2, "T": 3}).fillna(4) \
            .to_numpy(dtype=int)
        error_p = bases["quality"].to_numpy(dtype=float)[:, None]
        p_base = np.where(base_codes[:, None] == np.arange(4), 1 - error_p, error_p / 3)
        is_acgt = base_codes < 4
        column_counts = np.bincount(base_codes[is_acgt], minlength=4) + 1e-3
        allele_fractions = np.tile(column_counts / column_counts.sum(), (n_sources, 1))

    for _ in range(max_iter):

        # E-step, in log space: the likelihoods of whole reads are tiny. An expected number of
        # reads can collapse to zero, giving log(0) = -inf, which is handled correctly
        with np.errstate(divide="ignore"):
            log_joint = log_lik + np.log(expected_reads)
            if joint:
                # P(base | source) = Σ_k θ_s(k) P(base | k), reads x sources. einsum rather than
                # the @ operator: with Apple's Accelerate BLAS, numpy's matrix product raises
                # spurious overflow / invalid-value warnings (the result is correct)
                log_joint = log_joint + np.log(
                    np.einsum("rk,sk->rs", p_base, allele_fractions))
        log_posteriors = log_joint - logsumexp(log_joint, axis=1, keepdims=True)
        posteriors = np.exp(log_posteriors)

        # M-step. Each source's expected reads are the sum of its posteriors...
        new_expected_reads = posteriors.sum(axis=0)

        # ...except the target's, which are pulled toward a likely depth of coverage. If
        # r < 1, n_target + r - 1 can be negative: the Gamma density is then highest at zero
        if coverage_r is not None:
            n_target = new_expected_reads[target_column]
            new_expected_reads[target_column] = \
                (1 - coverage_p) * max(n_target + coverage_r - 1, 0.0)

        # Compare fractions of reads, so the tolerance does not depend on the depth
        fractions = expected_reads / expected_reads.sum()
        new_fractions = new_expected_reads / new_expected_reads.sum()
        converged = np.abs(new_fractions - fractions).max() < tol
        expected_reads = new_expected_reads

        # Joint EM: each source's allele fractions are its reads' base fractions, weighting
        # each read by the probability that it comes from the source
        if joint:
            counts = np.stack(
                [posteriors[is_acgt & (base_codes == k)].sum(axis=0) for k in range(4)],
                axis=1) + 1e-3
            new_allele_fractions = counts / counts.sum(axis=1, keepdims=True)
            converged = converged \
                and np.abs(new_allele_fractions - allele_fractions).max() < tol
            allele_fractions = new_allele_fractions

        if converged:
            break

    return (
        pd.DataFrame(posteriors, index=log_likelihoods.index, columns=sources),
        pd.Series(expected_reads, index=sources),
    )


def base_counts(
    var_bases: pd.DataFrame,
    posteriors: pd.DataFrame,
    kind: Literal["hard", "soft"] = "hard",
) -> pd.Series:
    """
    Count the bases at the candidate among the reads assigned to the target.

    Parameters
    ----------
    var_bases : pandas.DataFrame
        Bases at the candidate, indexed by read, with a ``base`` column.
    posteriors : pandas.DataFrame
        Probability that each read comes from each source (output of
        :func:`strain_posteriors`).
    kind : {"hard", "soft"}
        "hard": count the reads whose most likely source is the target. "soft": count the
        reads whose probability of coming from the target is at least 0.5 (a read whose most
        likely source is the target with a probability below 0.5 is not counted). Defaults to
        "hard".

    Returns
    -------
    pandas.Series
        Reads per base (A, C, G, T); reads with other bases are not counted.

    Raises
    ------
    ValueError
        If ``kind`` is not "hard" or "soft".
    """
    if kind == "hard":
        # Each read assigned to its most likely source
        is_target = posteriors.idxmax(axis=1).eq(TARGET) \
            .reindex(var_bases.index, fill_value=False)
    elif kind == "soft":
        is_target = posteriors[TARGET].reindex(var_bases.index, fill_value=0.0).ge(0.5)
    else:
        raise ValueError(f"Invalid kind: {kind}. Must be 'hard' or 'soft'.")

    return var_bases[is_target].base.value_counts().reindex(list(BASES), fill_value=0)


def allele_fraction_posterior(
    counts: pd.Series,
    prior_alpha: float = 1.0,
    credible_mass: float = 0.95,
) -> pd.DataFrame:
    """
    Allele fractions at a site from the read counts per base, under a Dirichlet–multinomial
    model.

    The allele fractions f = (f_A, f_C, f_G, f_T) have a Dirichlet prior with parameter
    ``prior_alpha`` for every base, and the counts are multinomial given f. The posterior is a
    Dirichlet with α_k = prior_alpha + count_k. With the uniform prior (prior_alpha = 1), the
    posterior mode is the observed fractions, count_k / n.

    Parameters
    ----------
    counts : pandas.Series
        Reads per base, indexed by base.
    prior_alpha : float
        Dirichlet prior parameter. Defaults to 1 (uniform).
    credible_mass : float
        Mass of the equal-tailed credible interval. Defaults to 0.95.

    Returns
    -------
    pandas.DataFrame
        Indexed by base, with columns:

        - ``count``: reads with the base;
        - ``alpha``: posterior Dirichlet parameter;
        - ``mode``: posterior mode, (α_k - 1) / (Σα - K), defined when every α_k ≥ 1 and
          Σα > K (NaN otherwise, e.g. without reads);
        - ``mean``: posterior mean, α_k / Σα;
        - ``lower``, ``upper``: equal-tailed credible interval, from the Beta(α_k, Σα - α_k)
          marginal.
    """
    alpha = counts.astype(float) + prior_alpha
    alpha_total = alpha.sum()
    n_bases = len(alpha)

    if (alpha >= 1).all() and alpha_total > n_bases:
        mode = (alpha - 1) / (alpha_total - n_bases)
    else:
        mode = pd.Series(np.nan, index=alpha.index)

    mean = alpha / alpha_total

    # Each allele fraction on its own follows a Beta(α_k, Σα - α_k) posterior
    tail = (1 - credible_mass) / 2
    lower = sps.beta.ppf(tail, alpha, alpha_total - alpha)
    upper = sps.beta.ppf(1 - tail, alpha, alpha_total - alpha)

    return pd.DataFrame({
        "count": counts,
        "alpha": alpha,
        "mode": mode,
        "mean": mean,
        "lower": lower,
        "upper": upper,
    })


def predict_alleles(
    allele_fractions: Optional[pd.DataFrame],
    min_af: float = 0.1,
    min_reads: int = 2,
) -> Set[str]:
    """
    The alleles the target carries: those with an allele fraction (posterior mode) of at
    least ``min_af`` and at least ``min_reads`` reads.

    Parameters
    ----------
    allele_fractions : pandas.DataFrame or None
        Output of :func:`allele_fraction_posterior` (or :func:`depth_check_alleles`), indexed
        by base. None gives no alleles.
    min_af : float
        Minimum allele fraction. Defaults to 0.1.
    min_reads : int
        Minimum reads. Defaults to 2.

    Returns
    -------
    set of str
        The predicted bases.
    """
    if allele_fractions is None:
        return set()
    is_present = allele_fractions["mode"].ge(min_af) & allele_fractions["count"].ge(min_reads)
    return set(allele_fractions.index[is_present])


def depth_check_alleles(
    allele_fractions: pd.DataFrame,
    coverage_r: Optional[float],
    coverage_p: Optional[float],
    multiallelic_prior: float = 0.5,
    min_af: float = 0.1,
    min_reads: int = 2,
) -> pd.DataFrame:
    """
    Check that the target's depth of coverage supports a prediction of more than one allele.

    Reads from a background strain that is identical to the target within the window cannot
    be told apart from the target's reads with the markers, so the EM can assign them to the
    target, which then seems to carry the background strain's allele as well as its own. The
    reads assigned to the target then exceed the target's depth of coverage, while the reads
    with the target's own allele have about the target's depth.

    The check applies where :func:`predict_alleles` gives k ≥ 2 alleles. With n the reads
    assigned to the target and n_a those with allele a, it compares two hypotheses under the
    NB of the target's depth of coverage:

    - multiallelic: the target carries every predicted allele. Likelihood NB(n).
    - single allele: the target carries one predicted allele, each equally likely, and the
      reads with the others are background reads. Likelihood (1/k) Σ_a NB(n_a).

    With π_m = ``multiallelic_prior``,

        P(multi | depths) = π_m NB(n) / (π_m NB(n) + (1 - π_m)(1/k) Σ_a NB(n_a)),

    computed in log space. If it is below 0.5, the target keeps only the predicted allele with
    the largest NB(n_a): the other predicted alleles' counts are set to 0, and the allele
    fractions are computed again.

    Parameters
    ----------
    allele_fractions : pandas.DataFrame
        Output of :func:`allele_fraction_posterior`, indexed by base.
    coverage_r, coverage_p : float or None
        The NB of the target's depth of coverage. If None, the check does not apply.
    multiallelic_prior : float
        π_m, from 0 to 1. Defaults to 0.5 (uninformative).
    min_af, min_reads : float, int
        Define the predicted alleles (see :func:`predict_alleles`).

    Returns
    -------
    pandas.DataFrame
        The allele fractions after the check, with three more columns, each the same for every
        base:

        - ``assigned_count``: reads with each base assigned to the target, before the check;
        - ``p_multiallelic``: P(multi | depths);
        - ``mlod``: log10 posterior odds of the multiallelic hypothesis, (log joint_multi -
          log joint_single) / ln 10. It never saturates, unlike log P, and its sign is the
          decision: MLOD ≥ 0 if and only if P ≥ 0.5, and P = 1 / (1 + 10^(-MLOD)).

        ``p_multiallelic`` and ``mlod`` are NaN where the check does not apply (fewer than two
        predicted alleles, or no NB).
    """
    from scipy.special import logsumexp

    checked = allele_fractions.assign(assigned_count=allele_fractions["count"],
                                      p_multiallelic=np.nan, mlod=np.nan)

    predicted = sorted(predict_alleles(allele_fractions, min_af, min_reads))
    if len(predicted) < 2 or coverage_r is None:
        return checked

    coverage = sps.nbinom(n=coverage_r, p=coverage_p)
    counts = allele_fractions["count"]

    # Log-likelihoods of the target's depth under each hypothesis (the counts are whole
    # numbers of reads)
    log_lik_multiallelic = coverage.logpmf(int(round(counts.sum())))
    log_lik_alleles = pd.Series(
        coverage.logpmf(np.round(counts[predicted].to_numpy()).astype(int)), index=predicted)
    log_lik_single = logsumexp(log_lik_alleles.to_numpy()) - np.log(len(predicted))

    # Posterior probability of the multiallelic hypothesis, in log space. A prior of 0 or 1
    # gives log(0) = -inf, which gives the correct posterior
    with np.errstate(divide="ignore", invalid="ignore"):
        log_joint_multiallelic = np.log(multiallelic_prior) + log_lik_multiallelic
        log_joint_single = np.log1p(-multiallelic_prior) + log_lik_single
        p_multiallelic = float(np.exp(
            log_joint_multiallelic - np.logaddexp(log_joint_multiallelic, log_joint_single)))
        mlod = float((log_joint_multiallelic - log_joint_single) / np.log(10))

    if not p_multiallelic < 0.5:
        return checked.assign(p_multiallelic=p_multiallelic, mlod=mlod)

    # Single allele: keep the predicted allele with the most likely depth, and attribute the
    # reads with the other predicted alleles to background strains
    kept_allele = log_lik_alleles.idxmax()
    target_counts = counts.copy()
    target_counts[[allele for allele in predicted if allele != kept_allele]] = 0

    return allele_fraction_posterior(target_counts, prior_alpha=1.0).assign(
        assigned_count=allele_fractions["count"], p_multiallelic=p_multiallelic, mlod=mlod)
