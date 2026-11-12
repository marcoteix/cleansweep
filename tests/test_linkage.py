"""Tests of cleansweep.linkage: the model at sites with markers."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from cleansweep.linkage import (
    TARGET, UNKNOWN, allele_fraction_posterior, base_counts, depth_check_alleles,
    predict_alleles, strain_log_likelihoods, strain_posteriors,
)

EPS = 1e-3          # error probability of every base (Phred 30)


def make_pileups(reads):
    """
    Hand-made pileups: reads as {name: {position: (base, ref_base)}}, all with error
    probability EPS.
    """
    rows = [(name, position, base, ref, EPS)
            for name, bases in reads.items() for position, (base, ref) in bases.items()]
    table = pd.DataFrame(rows, columns=["read", "position", "base", "ref_base", "quality"])
    return table.set_index(["read", "position"])


@pytest.fixture
def markers():
    # Strain s1 has an alt G at 100 (ref A); strain s2 an alt T at 200 (ref C), and an indel
    # marker at 300 that must be ignored
    return pd.DataFrame({"ref": ["A", "C", "."], "alt": ["G", "T", "A"],
                         "background_strain": ["s1", "s2", "s2"]},
                        index=pd.Index([100, 200, 300], name="position"))


class TestLikelihoods:

    def test_values(self, markers):
        pileups = make_pileups({
            "r_target": {100: ("A", "A"), 200: ("C", "C"), 150: ("G", "G")},
            "r_s1": {100: ("G", "A"), 200: ("C", "C")},
        })
        log_lik = strain_log_likelihoods(markers, pileups, unknown_divergence=0.002,
                                         exclude_positions=[150])
        assert list(log_lik.columns) == ["s1", "s2", TARGET, UNKNOWN]
        match, mismatch = np.log(1 - EPS), np.log(EPS / 3)
        assert log_lik.loc["r_target", TARGET] == pytest.approx(2 * match)
        assert log_lik.loc["r_target", "s1"] == pytest.approx(mismatch + match)
        assert log_lik.loc["r_s1", "s1"] == pytest.approx(2 * match)
        # s2 expects the reference at 100 (the read has G) and its alt T at 200 (the read has C)
        assert log_lik.loc["r_s1", "s2"] == pytest.approx(2 * mismatch)
        # Unknown strain, read base = reference base and read base != reference base
        delta = 0.002
        p_match = (1 - delta) * (1 - EPS) + delta * EPS / 3
        p_mismatch = (1 - delta) * EPS / 3 + delta * (1 - EPS) / 3 + 2 * delta * EPS / 9
        assert log_lik.loc["r_s1", UNKNOWN] == pytest.approx(np.log(p_mismatch)
                                                             + np.log(p_match))

    def test_excluded_position_changes_likelihood(self, markers):
        # A target read carrying a target variant at 150 looks like a background read unless
        # 150 is left out (as pass 2 does for called positions)
        pileups = make_pileups({"r": {100: ("A", "A"), 150: ("T", "G")}})
        kept = strain_log_likelihoods(markers, pileups, 0.002, exclude_positions=[])
        excluded = strain_log_likelihoods(markers, pileups, 0.002, exclude_positions=[150])
        assert excluded.loc["r", TARGET] > kept.loc["r", TARGET]
        assert excluded.loc["r", TARGET] - excluded.loc["r", UNKNOWN] > \
            kept.loc["r", TARGET] - kept.loc["r", UNKNOWN]


def simulated_reads(n_target, n_s1, n_unknown, rng):
    """Log-likelihoods of reads with known sources, and their bases at the candidate."""
    rows, var_bases = {}, {}
    for source, n in [(TARGET, n_target), ("s1", n_s1), (UNKNOWN, n_unknown)]:
        for i in range(n):
            name = f"{source}_{i}"
            # A target read matches the reference at s1's 3 markers; an s1 read carries them;
            # an unknown read matches the reference but has 2 mismatches elsewhere
            if source == TARGET:
                log_lik = {"s1": 3 * np.log(EPS / 3), TARGET: 0.0, UNKNOWN: -0.01}
                base = "A"
            elif source == "s1":
                log_lik = {"s1": 0.0, TARGET: 3 * np.log(EPS / 3), UNKNOWN: 3 * np.log(0.0007)}
                base = "G"
            else:
                log_lik = {"s1": 5 * np.log(EPS / 3), TARGET: 2 * np.log(EPS / 3),
                           UNKNOWN: 2 * np.log(0.0007)}
                base = "T"
            rows[name] = log_lik
            var_bases[name] = (base, EPS)
    log_likelihoods = pd.DataFrame(rows).T[["s1", TARGET, UNKNOWN]]
    var_bases = pd.DataFrame(var_bases, index=["base", "quality"]).T
    var_bases["quality"] = var_bases["quality"].astype(float)
    return log_likelihoods, var_bases


class TestEM:

    @pytest.mark.parametrize("joint, coverage", [
        (True, None), (False, (80.0, 80.0 / 130.0)), (True, (80.0, 80.0 / 130.0))])
    def test_recovers_sources(self, joint, coverage):
        log_lik, var_bases = simulated_reads(50, 30, 10, np.random.default_rng(0))
        posteriors, expected = strain_posteriors(
            log_lik, coverage_r=None if coverage is None else coverage[0],
            coverage_p=None if coverage is None else coverage[1],
            var_bases=var_bases if joint else None)
        assigned = posteriors.idxmax(axis=1)
        truth = [name.rsplit("_", 1)[0] for name in posteriors.index]
        assert (assigned.to_numpy() == np.array(truth)).mean() >= 0.95
        assert np.allclose(posteriors.sum(axis=1), 1)
        assert expected[TARGET] == pytest.approx(50, rel=0.2)

    def test_plain_em_marker_reads(self):
        # Without the coverage term and the joint EM, the unknown strain can take reads that
        # match the reference (the target's), but reads with markers go to their strain
        log_lik, _ = simulated_reads(50, 30, 10, np.random.default_rng(0))
        posteriors, expected = strain_posteriors(log_lik)
        is_s1 = posteriors.index.str.startswith("s1_")
        assert (posteriors.idxmax(axis=1)[is_s1] == "s1").all()
        assert expected.sum() == pytest.approx(len(log_lik))

    def test_coverage_term_pulls_target(self):
        # Reads that fit the target and the unknown strain equally: the coverage prior decides
        log_lik = pd.DataFrame({TARGET: np.zeros(100), UNKNOWN: np.zeros(100)},
                               index=[f"r{i}" for i in range(100)])
        _, without = strain_posteriors(log_lik)
        r, p = 1000.0, 1000.0 / 1080.0            # NB mean 80
        _, with_coverage = strain_posteriors(log_lik, coverage_r=r, coverage_p=p)
        assert without[TARGET] == pytest.approx(50, rel=0.01)
        assert with_coverage[TARGET] > 70


class TestCounts:

    def test_hard_and_soft(self):
        var_bases = pd.DataFrame({"base": ["A", "A", "G", "N"]}, index=["a", "b", "c", "d"])
        posteriors = pd.DataFrame({TARGET: [0.9, 0.45, 0.6, 0.9], "s1": [0.1, 0.3, 0.4, 0.1],
                                   UNKNOWN: [0.0, 0.25, 0.0, 0.0]}, index=["a", "b", "c", "d"])
        hard = base_counts(var_bases, posteriors, "hard")
        soft = base_counts(var_bases, posteriors, "soft")
        # Read b's most likely source is the target, but P(target) < 0.5
        assert hard.tolist() == [2, 0, 1, 0]
        assert soft.tolist() == [1, 0, 1, 0]
        with pytest.raises(ValueError):
            base_counts(var_bases, posteriors, "other")


class TestAlleleFractions:

    def test_posterior(self):
        counts = pd.Series([30, 0, 10, 0], index=list("ACGT"))
        fractions = allele_fraction_posterior(counts)
        assert fractions["mode"].tolist() == pytest.approx([0.75, 0, 0.25, 0])
        assert fractions["mean"].tolist() == pytest.approx([31 / 44, 1 / 44, 11 / 44, 1 / 44])
        assert fractions.loc["A", "lower"] == pytest.approx(sps.beta.ppf(0.025, 31, 13))
        assert fractions.loc["A", "upper"] == pytest.approx(sps.beta.ppf(0.975, 31, 13))

    def test_no_reads(self):
        fractions = allele_fraction_posterior(pd.Series(0, index=list("ACGT")))
        assert fractions["mode"].isna().all()
        assert predict_alleles(fractions) == set()

    def test_predict(self):
        fractions = allele_fraction_posterior(pd.Series([40, 1, 9, 0], index=list("ACGT")))
        assert predict_alleles(fractions, min_af=0.1, min_reads=2) == {"A", "G"}
        assert predict_alleles(fractions, min_af=0.2, min_reads=2) == {"A"}
        assert predict_alleles(None) == set()


class TestDepthCheck:

    R, P = 300.0, 300.0 / 350.0       # NB mean 50, sd about 7.6

    def _check(self, counts, prior=0.5):
        fractions = allele_fraction_posterior(pd.Series(counts, index=list("ACGT")))
        return depth_check_alleles(fractions, self.R, self.P, multiallelic_prior=prior)

    def test_kept_multiallelic(self):
        checked = self._check([25, 0, 25, 0])          # n = 50, the target's depth
        assert checked["p_multiallelic"].iloc[0] > 0.5
        assert checked["mlod"].iloc[0] > 0
        assert predict_alleles(checked) == {"A", "G"}

    def test_collapsed_to_single_allele(self):
        checked = self._check([50, 0, 45, 0])          # n = 95: too many for the target
        p = checked["p_multiallelic"].iloc[0]
        assert p < 0.5 and checked["mlod"].iloc[0] < 0
        assert predict_alleles(checked) == {"A"}
        assert checked["assigned_count"].tolist() == [50, 0, 45, 0]
        assert checked["count"].tolist() == [50, 0, 0, 0]

    def test_mlod_matches_probability(self):
        for counts in ([25, 0, 25, 0], [50, 0, 45, 0], [30, 0, 30, 0]):
            checked = self._check(counts)
            p, mlod = checked["p_multiallelic"].iloc[0], checked["mlod"].iloc[0]
            assert p == pytest.approx(1 / (1 + 10 ** (-mlod)))
            assert (mlod >= 0) == (p >= 0.5)

    def test_not_applicable(self):
        checked = self._check([50, 0, 1, 0])           # one predicted allele
        assert checked["p_multiallelic"].isna().all() and checked["mlod"].isna().all()
        fractions = allele_fraction_posterior(pd.Series([25, 0, 25, 0], index=list("ACGT")))
        no_coverage = depth_check_alleles(fractions, None, None)
        assert no_coverage["p_multiallelic"].isna().all()

    def test_prior_extremes(self):
        assert self._check([50, 0, 45, 0], prior=1.0)["p_multiallelic"].iloc[0] == 1.0
        assert self._check([25, 0, 25, 0], prior=0.0)["p_multiallelic"].iloc[0] == 0.0
