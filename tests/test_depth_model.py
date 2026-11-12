"""Tests of cleansweep.depth_model: the model at sites without markers."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from cleansweep.depth_model import (
    DepthModel, allele_fractions_without_markers, fit_background_kde, fit_target_prior,
    target_posterior,
)

R, P = 300.0, 300.0 / 400.0          # NB mean 100


@pytest.fixture
def model():
    background = sps.nbinom(10, 10 / 40).rvs(size=500, random_state=1)   # mean 30
    return DepthModel(R, P, background_kde=fit_background_kde(background),
                      cutoff_quantile=0.1)


class TestLikelihoods:

    def test_cutoff_rules_out_hypotheses(self, model):
        cutoff = model.min_target_depth
        assert cutoff == sps.nbinom(R, P).ppf(0.1)
        log_lik = model.log_likelihoods([30, 100, 20, np.nan], [100, 30, 20, 50])
        # The alt has the target's depth: "background" is ruled out (ref below the cut-off)
        assert np.isfinite(log_lik.loc[0, "target"]) and log_lik.loc[0, "background"] == -np.inf
        assert log_lik.loc[1, "target"] == -np.inf and np.isfinite(log_lik.loc[1, "background"])
        assert (log_lik.loc[2] == -np.inf).all()
        assert log_lik.loc[3].isna().all()

    def test_formula(self, model):
        log_lik = model.log_likelihoods([30], [100])
        nb, kde = sps.nbinom(R, P), model.background_kde
        assert log_lik.loc[0, "target"] == pytest.approx(nb.logpmf(100) + kde.logpdf(30)[0])

    def test_target_only(self):
        model = DepthModel(R, P, background_kde=None, cutoff_quantile=0.1)
        log_lik = model.log_likelihoods([95], [98])
        nb = sps.nbinom(R, P)
        assert log_lik.loc[0, "target"] == pytest.approx(nb.logpmf(98))
        assert log_lik.loc[0, "background"] == pytest.approx(nb.logpmf(95))

    def test_kde_needs_two_distinct_depths(self):
        with pytest.raises(ValueError):
            fit_background_kde([10])
        with pytest.raises(ValueError):
            fit_background_kde([10, 10, 10])


class TestPosterior:

    def test_formula(self):
        lt, lb, prior = -10.0, -12.0, 0.3
        expected = prior * np.exp(lt) / (prior * np.exp(lt) + (1 - prior) * np.exp(lb))
        assert target_posterior(lt, lb, prior) == pytest.approx(expected)
        assert target_posterior(-np.inf, -5.0, 0.5) == 0.0
        assert np.isnan(target_posterior(-np.inf, -np.inf, 0.5))

    def test_prior_converges_from_any_start(self, model):
        rng = np.random.default_rng(2)
        n = 400
        is_target = rng.random(n) < 0.3
        target_depth = sps.nbinom(R, P).rvs(size=n, random_state=rng)
        background_depth = sps.nbinom(10, 10 / 40).rvs(size=n, random_state=rng)
        alt = np.where(is_target, target_depth, background_depth)
        ref = np.where(is_target, background_depth, target_depth)
        log_lik = model.log_likelihoods(ref, alt)
        fits = [fit_target_prior(log_lik, initial_prior=start) for start in (0.01, 0.5, 0.99)]
        assert all(fit.converged for fit in fits)
        assert max(fit.prior for fit in fits) - min(fit.prior for fit in fits) < 1e-6
        assert fits[0].prior == pytest.approx(0.3, abs=0.06)

    def test_prior_needs_usable_candidates(self, model):
        log_lik = pd.DataFrame({"target": [-np.inf, np.nan], "background": [-np.inf, np.nan]})
        with pytest.raises(ValueError):
            fit_target_prior(log_lik)


class TestAlleleFractions:

    def test_target_carries_alt(self):
        fractions = allele_fractions_without_markers("A", "G", 30, 100, -5.0, -20.0, 0.5)
        assert fractions.loc["G", "mode"] == 1 and fractions.loc["A", "mode"] == 0
        assert fractions.loc["G", "mean"] == pytest.approx(target_posterior(-5.0, -20.0, 0.5))
        assert fractions.loc["G", "count"] == 100 and fractions.loc["A", "count"] == 30
        assert fractions[["alpha", "lower", "upper"]].isna().all().all()

    def test_target_carries_ref(self):
        fractions = allele_fractions_without_markers("A", "G", 100, 30, -20.0, -5.0, 0.5)
        assert fractions.loc["A", "mode"] == 1 and fractions.loc["G", "mode"] == 0

    def test_no_decision(self):
        assert allele_fractions_without_markers("A", "G", 10, 10, -np.inf, -np.inf, 0.5) is None
        assert allele_fractions_without_markers("A", "G", np.nan, 10, np.nan, np.nan, 0.5) \
            is None
