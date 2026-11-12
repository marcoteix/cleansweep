"""Tests of cleansweep.coverage: the negative binomial fits of the target's depth."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

import cleansweep.coverage as coverage_module
from cleansweep.coverage import draw_gap_sites, fit_coverage, fit_negative_binomial, gap_positions
from cleansweep.reads import ReadFilters


class TestNegativeBinomial:

    @pytest.mark.parametrize("r, p", [(5.0, 0.05), (80.0, 0.45), (300.0, 0.75)])
    def test_recovers_parameters(self, r, p):
        depths = sps.nbinom(r, p).rvs(size=50_000, random_state=1)
        fit = fit_negative_binomial(depths)
        mean = r * (1 - p) / p
        assert fit.converged
        assert fit.r * (1 - fit.p) / fit.p == pytest.approx(mean, rel=0.02)
        assert fit.r == pytest.approx(r, rel=0.15)

    def test_truncated_fit_is_not_narrower(self):
        r, p = 80.0, 0.45
        depths = sps.nbinom(r, p).rvs(size=50_000, random_state=2)
        # Keep the depths within 1.5 standard deviations of the median (a narrow window, so
        # the truncation matters; with very narrow windows the fit is poorly identified)
        median, sd = np.median(depths), np.sqrt(r * (1 - p) / p ** 2)
        lower, upper = int(np.ceil(median - 1.5 * sd)), int(np.floor(median + 1.5 * sd))
        central = depths[(depths >= lower) & (depths <= upper)]

        truncated = fit_negative_binomial(central, lower=lower, upper=upper)
        naive = fit_negative_binomial(central)
        variance = r * (1 - p) / p ** 2

        def var(fit):
            return fit.r * (1 - fit.p) / fit.p ** 2

        # Fitting the central depths as if they were untruncated gives a narrower NB; the
        # truncated fit recovers the full distribution
        assert var(naive) < 0.7 * variance
        assert var(truncated) == pytest.approx(variance, rel=0.1)

    def test_bounds_validation(self):
        with pytest.raises(ValueError):
            fit_negative_binomial([5, 6, 7], lower=5)
        with pytest.raises(ValueError):
            fit_negative_binomial([5, 6, 70], lower=5, upper=10)


class TestGapSites:

    def test_single_contig_matches_prototype(self):
        # The prototype draws from the sorted unique gap positions of the single contig
        gaps = pd.DataFrame({"contig": "c", "start": [1, 500, 450], "end": [100, 900, 520]})
        expected_positions = np.unique(np.concatenate(
            [np.arange(1, 101), np.arange(500, 901), np.arange(450, 521)]))
        expected = np.sort(np.random.default_rng(23).choice(expected_positions, size=200,
                                                            replace=False))
        drawn = draw_gap_sites(gaps, {"c": 1000}, 200, random_state=23)
        assert drawn.position.tolist() == expected.tolist()
        assert set(drawn.contig) == {"c"}

    def test_multi_contig(self):
        gaps = pd.DataFrame({"contig": ["a", "b"], "start": [1, 1], "end": [100, 300]})
        drawn = draw_gap_sites(gaps, {"a": 100, "b": 300}, 400, random_state=1)
        assert len(drawn) == 400                    # every gap position
        drawn = draw_gap_sites(gaps, {"a": 100, "b": 300}, 100, random_state=1)
        assert len(drawn) == 100 and set(drawn.contig) == {"a", "b"}
        # Sorted by contig (in contig order), then position
        assert drawn.contig.tolist() == sorted(drawn.contig.tolist())
        for _, rows in drawn.groupby("contig"):
            assert rows.position.is_monotonic_increasing

    def test_ends_clipped(self):
        positions = gap_positions(pd.DataFrame({"contig": "c", "start": [90], "end": [500]}),
                                  {"c": 100})
        assert positions.position.tolist() == list(range(90, 101))


class TestFitCoverage:

    def _fake_counts(self, monkeypatch, depths):
        """Make filtered_base_counts return the given depths (all as A reads)."""
        def fake(bam, sites, filters, threads=1, **kwargs):
            counts = np.zeros((len(sites), 5), dtype=int)
            counts[:, 0] = depths[:len(sites)]
            return pd.DataFrame(counts, columns=["A", "C", "G", "T", "other"])
        monkeypatch.setattr(coverage_module, "filtered_base_counts", fake)

    def test_robust_to_inflated_depths(self, monkeypatch):
        rng = np.random.default_rng(3)
        r, p = 100.0, 0.5                                   # mean 100
        depths = sps.nbinom(r, p).rvs(size=20_000, random_state=rng)
        # 20% of the gap positions inflated by an unknown background strain
        inflated = rng.random(len(depths)) < 0.2
        depths[inflated] += sps.nbinom(20, 0.1).rvs(size=inflated.sum(), random_state=rng)
        self._fake_counts(monkeypatch, depths)

        gaps = pd.DataFrame({"contig": "c", "start": [1], "end": [20_000]})
        fit = fit_coverage("unused.bam", gaps, {"c": 20_000}, ReadFilters(), n_sites=20_000,
                           random_state=1)
        assert fit.mean == pytest.approx(100, rel=0.05)
        assert fit.n_central < fit.n_sites
        assert fit.lower_depth == int(np.ceil(0.5 * fit.median))

    def test_median_zero_raises(self, monkeypatch):
        self._fake_counts(monkeypatch, np.zeros(1000, dtype=int))
        gaps = pd.DataFrame({"contig": "c", "start": [1], "end": [1000]})
        with pytest.raises(ValueError, match="median depth"):
            fit_coverage("unused.bam", gaps, {"c": 1000}, ReadFilters(), n_sites=500)

    def test_no_gaps_raises(self):
        gaps = pd.DataFrame({"contig": pd.Series(dtype=str), "start": pd.Series(dtype=int),
                             "end": pd.Series(dtype=int)})
        with pytest.raises(ValueError, match="no gaps"):
            fit_coverage("unused.bam", gaps, {"c": 1000}, ReadFilters())

    def test_on_simulated_sample(self, sim_sample):
        gaps = pd.DataFrame({"contig": ["T1", "T1", "T2"], "start": [1, 16001, 1],
                             "end": [4000, 20000, 5000]})
        fit = fit_coverage(sim_sample.bam, gaps, sim_sample.contigs, ReadFilters(),
                           n_sites=3000, random_state=23, threads=2)
        assert fit.mean == pytest.approx(50, rel=0.15)
        assert fit.converged
