"""
Tests for the filter pipeline.

Tier 1 — unit tests (pure Python, no subprocess, no file I/O).
Tier 2 — integration tests using synthetic fixtures from conftest.py.
"""
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy import stats as sps

import joblib

from cleansweep.augment import AugmentVariantCalls
from cleansweep.coverage import CoverageEstimator
from cleansweep.filter import NucmerSNPFilter, VCFFilter
from cleansweep.mcmc import BaseCountFilter
from conftest import (
    PILON_AMB_LOWCOV,
    PILON_BACKGROUND,
    PILON_CHROM,
    PILON_INDEL,
    PILON_LOW_COV,
    PILON_REFVAR,
    PILON_TRUE_VARIANTS,
)


# ---------------------------------------------------------------------------
# Tier 1 — Unit tests
# ---------------------------------------------------------------------------

class TestCoverageEstimatorEstimate:
    """Focused subset; full coverage is in test_coverage.py."""

    def test_median_returned_as_coverage(self):
        depths = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        coverage, _ = CoverageEstimator().estimate(depths)
        assert coverage == 30.0

    def test_no_dist_when_use_mle_false(self):
        depths = np.array([40.0, 50.0, 60.0])
        _, dist = CoverageEstimator().estimate(depths, use_mle=False)
        assert dist is None

    def test_dist_returned_when_use_mle_true(self):
        rng = np.random.default_rng(0)
        depths = rng.negative_binomial(5, 0.1, size=500).astype(float)
        _, dist = CoverageEstimator().estimate(depths, use_mle=True)
        assert dist is not None


class TestBaseCountFilterFast:

    def _make_vcf_df(self, n_true=30, n_false=20, seed=99):
        rng = np.random.default_rng(seed)
        true_r, true_p = 8.0, 0.12   # mean ~59

        alt_bc_true  = rng.negative_binomial(true_r, true_p, size=n_true)
        ref_bc_true  = rng.integers(0, 5, size=n_true)
        alt_bc_false = rng.integers(0, 5, size=n_false)
        ref_bc_false = rng.negative_binomial(true_r, true_p, size=n_false)

        return (
            pd.DataFrame({
                "alt_bc": np.concatenate([alt_bc_true, alt_bc_false]),
                "ref_bc": np.concatenate([ref_bc_true, ref_bc_false]),
            }),
            sps.nbinom(true_r, true_p)
        )

    def test_true_variants_mostly_positive_ll(self):
        df, dist = self._make_vcf_df()
        filt = BaseCountFilter(power=0.975)
        ll = filt.fit_fast(vcf=df.iloc[:30], distribution=dist)
        assert (ll > 0).sum() > 20

    def test_false_variants_mostly_negative_ll(self):
        df, dist = self._make_vcf_df()
        filt = BaseCountFilter(power=0.975)
        ll = filt.fit_fast(vcf=df.iloc[30:], distribution=dist)
        assert (ll < 0).sum() > 15

    def test_raises_without_distribution_in_fast_mode(self):
        filt = BaseCountFilter()
        df = pd.DataFrame({"alt_bc": [5, 10], "ref_bc": [50, 40]})
        with pytest.raises(ValueError, match="no distribution"):
            filt.fit(
                vcf=df,
                query_coverage_estimate=50.0,
                method="fast",
                distribution=None,
            )

    def test_fit_fast_preserves_index(self):
        rng = np.random.default_rng(0)
        dist = sps.nbinom(5, 0.08)
        df = pd.DataFrame(
            {"alt_bc": rng.integers(0, 60, 10), "ref_bc": rng.integers(0, 60, 10)},
            index=range(100, 110),
        )
        filt = BaseCountFilter(power=0.975)
        ll = filt.fit_fast(vcf=df, distribution=dist)
        assert list(ll.index) == list(df.index)


class TestNucmerSNPFilter:

    def test_snps_in_nucmer_set_marked_fail(self):
        vcf = pd.DataFrame({"pos": [100, 200, 300, 400]})
        nucmer = pd.DataFrame({"pos": [200, 400]})
        result = NucmerSNPFilter().filter(vcf, nucmer)
        assert result.loc[result.pos == 100, "snp_filter"].iloc[0] == "PASS"
        assert result.loc[result.pos == 200, "snp_filter"].iloc[0] == "FAIL"
        assert result.loc[result.pos == 300, "snp_filter"].iloc[0] == "PASS"
        assert result.loc[result.pos == 400, "snp_filter"].iloc[0] == "FAIL"

    def test_empty_nucmer_snps_passes_all(self):
        vcf = pd.DataFrame({"pos": [100, 200, 300]})
        result = NucmerSNPFilter().filter(vcf, pd.DataFrame({"pos": []}))
        assert (result.snp_filter == "PASS").all()


# ---------------------------------------------------------------------------
# Tier 2 — Integration tests (uses session-scoped conftest fixtures)
# ---------------------------------------------------------------------------

class TestFilterCLIFast:

    _base_opts = [
        "--method", "fast", "--variants",
        "-dp", "0", "-a", "5", "-r", "0",
        "-Nc", "500", "-s", "42", "-V", "0",
    ]

    def test_returns_zero(self, synthetic_vcf, synthetic_swp, tmp_path):
        cmd = [
            "cleansweep", "filter",
            str(synthetic_vcf), str(synthetic_swp),
            str(tmp_path / "out"),
        ] + self._base_opts
        rc = subprocess.run(cmd, capture_output=True)
        assert rc.returncode == 0, rc.stderr.decode()

    def test_creates_output_vcf_and_swp(self, synthetic_vcf, synthetic_swp, tmp_path):
        outdir = tmp_path / "out2"
        cmd = [
            "cleansweep", "filter",
            str(synthetic_vcf), str(synthetic_swp),
            str(outdir),
        ] + self._base_opts
        subprocess.run(cmd, capture_output=True, check=True)
        assert (outdir / "cleansweep.variants.vcf").exists()
        assert (outdir / "cleansweep.filter.swp").exists()


# ---------------------------------------------------------------------------
# Tier 1 — FILTER rules, seeds and candidate selection
# ---------------------------------------------------------------------------

class TestFilterTags:
    """VCFFilter assigns FILTER values with a fixed precedence (later rules win)."""

    def test_precedence(self):
        candidates = pd.DataFrame({
            "p_alt":      [2.0,    -3.0,   2.0,     2.0,     2.0,    2.0,     None],
            "low_alt_bc": [False,  False,  True,    False,   True,   False,   False],
            "snp_filter": ["PASS", "PASS", "PASS",  "FAIL",  "FAIL", "PASS",  "PASS"],
            "low_ref_bc": [False,  False,  False,   False,   True,   True,    False],
            "low_cov":    [False,  False,  False,   False,   False,  True,    False],
        })
        tagged = VCFFilter()._VCFFilter__add_filter_tag(candidates, bias=0)
        assert tagged.cleansweep_filter.tolist() == [
            "PASS", "FAIL", "LowAltBC", "RefVar", "PASS", "LowCov", "FAIL"
        ]


class TestCoverageSampling:

    def _sample(self, pilon_vcf, seed):
        gaps = pd.DataFrame({"end": [-1]}, index=pd.Index([1], name="start"))
        lines = CoverageEstimator(random_state=seed).downsample_vcf_depths(
            pilon_vcf, PILON_CHROM, gaps, n_lines=50
        )
        return lines[1].tolist()

    def test_same_seed_same_sites(self, pilon_vcf):
        assert self._sample(pilon_vcf, 1) == self._sample(pilon_vcf, 1)

    def test_different_seed_different_sites(self, pilon_vcf):
        assert self._sample(pilon_vcf, 1) != self._sample(pilon_vcf, 2)

    def test_no_gaps_raises(self, pilon_vcf):
        empty = pd.DataFrame({"end": []}, index=pd.Index([], name="start"))
        with pytest.raises(ValueError):
            CoverageEstimator().downsample_vcf_depths(pilon_vcf, PILON_CHROM, empty)

    def _put_bcftools_on_path(self, script, tmp_path, monkeypatch):
        """Put a shell script named bcftools first on the PATH."""
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        bcftools = fake_bin / "bcftools"
        bcftools.write_text(f"#!/bin/sh\n{script}\n")
        bcftools.chmod(0o755)
        monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")

    def test_bcftools_warnings_are_not_errors(self, pilon_vcf, tmp_path, monkeypatch):
        # Newer bcftools versions warn that Pilon declares MQ as Integer
        self._put_bcftools_on_path(
            'echo "[W::bcf_hdr_check_sanity] MQ should be declared as Type=Float" >&2\n'
            f'exec "{shutil.which("bcftools")}" "$@"',
            tmp_path, monkeypatch,
        )
        assert len(self._sample(pilon_vcf, 1)) == 50

    def test_failed_bcftools_raises(self, pilon_vcf, tmp_path, monkeypatch):
        self._put_bcftools_on_path('echo "[E::fake] error" >&2\nexit 1', tmp_path, monkeypatch)
        with pytest.raises(RuntimeError, match="fake"):
            self._sample(pilon_vcf, 1)


class TestAugment:

    def test_candidates(self, pilon_vcf, tmp_path):
        candidates = AugmentVariantCalls().augment(
            pilon_vcf, PILON_CHROM, min_alt_bc=5, output=tmp_path / "augmented.vcf"
        )
        expected = (
            set(PILON_TRUE_VARIANTS) | set(PILON_BACKGROUND) | set(PILON_AMB_LOWCOV) | {PILON_REFVAR}
        )
        # Background alleles are candidates although Pilon did not call them (AC=0)
        assert set(candidates.pos) == expected


class TestBaseCountFilterSettings:

    def test_rejects_overdispersion_below_half(self):
        with pytest.raises(ValueError):
            BaseCountFilter(max_overdispersion=0.1)

    def test_unknown_method_raises(self):
        df = pd.DataFrame({"alt_bc": [5], "ref_bc": [50]})
        with pytest.raises(ValueError, match="unknown method"):
            BaseCountFilter().fit(vcf=df, query_coverage_estimate=50.0, method="mcmc")

    def test_overdispersion_estimate_is_clipped(self, monkeypatch):
        """The model clips the overdispersion, so its estimate is the mean of the clipped samples."""
        samples = {
            "query_overdispersion": (("chain", "draw"), [[0.1, 0.5, 0.9, 0.95]]),
            "alt_prob": (("chain", "draw"), [[0.2, 0.4, 0.6, 0.8]]),
        }
        monkeypatch.setattr(
            "cleansweep.mcmc.pm.sample", lambda **kwargs: {"posterior": xr.Dataset(samples)}
        )
        bf = BaseCountFilter(max_overdispersion=0.7)
        bf.fit_mcmc(pd.DataFrame({"alt_bc": [40, 50, 5], "ref_bc": [5, 0, 45]}), 50.0)

        # Clipped to [0.3, 0.7]: (0.3 + 0.5 + 0.7 + 0.7) / 4 = 0.55, then
        # converted to the Negative Binomial alpha
        assert bf.dist_params["query_overdispersion"] == pytest.approx(50 * 10 ** (0.55 * 3 - 1.5))
        assert bf.dist_params["alt_prob"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Tier 2 — `cleansweep filter` on a Pilon-style VCF
# ---------------------------------------------------------------------------

def _calls(outdir):
    """{position: (FILTER, GT, INFO fields)} from a cleansweep.variants.vcf."""
    calls = {}
    for line in (outdir / "cleansweep.variants.vcf").read_text().splitlines():
        if not line.startswith("#"):
            f = line.split("\t")
            calls[int(f[1])] = (f[6], f[9], f[7].split(";"))
    return calls


class TestFilterOnPilonVcf:

    def test_output_reads_without_warnings(self, pilon_filter_output):
        rc = subprocess.run(
            ["bcftools", "view", "-o", "/dev/null", str(pilon_filter_output / "cleansweep.variants.vcf")],
            capture_output=True, text=True,
        )
        assert rc.returncode == 0 and rc.stderr == ""

    def test_target_variants_pass(self, pilon_filter_output):
        calls = _calls(pilon_filter_output)
        assert all(calls[p][:2] == ("PASS", "1") for p in PILON_TRUE_VARIANTS)

    def test_background_alleles_fail(self, pilon_filter_output):
        calls = _calls(pilon_filter_output)
        assert all(calls[p][:2] == ("FAIL", "0") for p in PILON_BACKGROUND + PILON_AMB_LOWCOV)
        assert "PILON=Amb,LowCov" in calls[PILON_AMB_LOWCOV[0]][2]

    def test_other_tags(self, pilon_filter_output):
        calls = _calls(pilon_filter_output)
        assert calls[PILON_REFVAR][0] == "RefVar"
        assert calls[PILON_LOW_COV[0]][0] == "LowCov"
        assert PILON_INDEL not in calls

    def test_seed_is_used_everywhere(self, pilon_filter_output):
        saved = joblib.load(pilon_filter_output / "cleansweep.filter.swp")
        assert saved.random_state == 7
        assert saved.coverage_estimator.random_state == 7
        assert saved.basecount_filter.random_state == 7

    def test_variants_only_output(self, pilon_vcf, pilon_swp, tmp_path):
        rc = subprocess.run(
            [
                "cleansweep", "filter", str(pilon_vcf), str(pilon_swp), str(tmp_path / "out"),
                "--method", "fast", "--variants", "-dp", "5", "-a", "5", "-r", "0", "-V", "0",
            ],
            capture_output=True,
        )
        assert rc.returncode == 0, rc.stderr.decode()
        calls = _calls(tmp_path / "out")
        # Only candidates are written: no reference calls
        assert set(PILON_TRUE_VARIANTS) <= set(calls) and 100 not in calls


@pytest.fixture(scope="module")
def mixture_output(tmp_path_factory, pilon_vcf, pilon_swp):
    """`cleansweep filter --method mixture` with a very short MCMC run."""
    outdir = tmp_path_factory.mktemp("mixture") / "out"
    rc = subprocess.run(
        [
            "cleansweep", "filter", str(pilon_vcf), str(pilon_swp), str(outdir),
            "--method", "mixture", "-dp", "5", "-a", "5", "-r", "0", "-d", "1.0",
            "-nc", "1", "-nd", "100", "-nb", "100", "-t", "1", "-s", "3", "-V", "0",
        ],
        capture_output=True,
    )
    assert rc.returncode == 0, rc.stderr.decode()
    return outdir


class TestFilterMixture:

    def test_writes_posterior_samples(self, mixture_output):
        assert (mixture_output / "cleansweep.posterior.swp").exists()

    def test_target_variants_pass(self, mixture_output):
        calls = _calls(mixture_output)
        passing = [p for p in PILON_TRUE_VARIANTS if calls[p][0] == "PASS"]
        assert len(passing) >= 0.8 * len(PILON_TRUE_VARIANTS)

    def test_background_alleles_fail(self, mixture_output):
        calls = _calls(mixture_output)
        assert all(calls[p][0] == "FAIL" for p in PILON_BACKGROUND)

    def test_estimates_are_stored(self, mixture_output):
        saved = joblib.load(mixture_output / "cleansweep.filter.swp")
        params = saved.basecount_filter.dist_params
        assert set(params) == {"query_overdispersion", "alt_prob"}
        assert params["query_overdispersion"] > 0 and 0 < params["alt_prob"] < 1
