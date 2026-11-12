"""Tests of the .csp summary (cleansweep.summary) and of cleansweep inspect."""

import json

import joblib
import pytest

from cleansweep.inspect import Inspector
from cleansweep.summary import FilterSummary, load_summary, save_summary
from conftest import HAS_BCFTOOLS

pytestmark = pytest.mark.skipif(not HAS_BCFTOOLS, reason="bcftools not available")


class TestSummary:

    def test_round_trip(self, sim_filter_run, tmp_path):
        _, summary = sim_filter_run
        save_summary(summary, tmp_path / "x.csp")
        loaded = load_summary(tmp_path / "x.csp")
        assert isinstance(loaded, FilterSummary)
        assert loaded.coverage.r == summary.coverage.r
        assert loaded.counts == summary.counts
        assert (loaded.coverage.depths == summary.coverage.depths).all()

    def test_file_written_by_filter(self, sim_filter_run):
        outdir, summary = sim_filter_run
        loaded = load_summary(outdir / "cleansweep.filter.csp")
        assert loaded.sample_name == summary.sample_name
        assert loaded.parameters["min_ref_bc"] == 20 and loaded.parameters["window"] == 1000

    def test_old_file_rejected(self, tmp_path):
        # A CleanSweep 1.0 .filter.swp held another object (here, a dict)
        joblib.dump({"method": "fast"}, tmp_path / "cleansweep.filter.swp")
        with pytest.raises(ValueError, match="not a CleanSweep 2 summary"):
            load_summary(tmp_path / "cleansweep.filter.swp")


class TestInspect:

    def test_report(self, sim_filter_run):
        outdir, summary = sim_filter_run
        report = Inspector().report(outdir / "cleansweep.variants.vcf.gz",
                                    outdir / "cleansweep.filter.csp")
        json.dumps(report)                                   # serializable
        stats = report["VCF statistics"]
        for key in ["Lines per FILTER", "Calls (GT 1) per FILTER", "Sites by method",
                    "Multiallelic sites", "Nucleotide diversity (pi)",
                    "Depths of called alleles", "Depths of uncalled alleles"]:
            assert key in stats
        by_method = stats["Sites by method"]
        assert by_method["LINKAGE"]["Positions"] == summary.counts["sites_per_method"]["LINKAGE"]
        assert by_method["DEPTH"]["Positions"] == summary.counts["sites_per_method"]["DEPTH"]
        assert by_method["MARKER"]["Lines per FILTER"] == {
            "RefVar": summary.counts["sites_per_method"]["MARKER"]}
        assert stats["Multiallelic sites"]["Total"] >= 1
        assert stats["Nucleotide diversity (pi)"] > 0
        assert stats["Calls (GT 1) per FILTER"] == summary.counts["calls_per_filter"]

        info = report["CleanSweep filter information"]
        assert info["Target depth of coverage (negative binomial)"]["r"] == \
            pytest.approx(summary.coverage.r)
        assert info["Model of candidates without markers"]["Prior probability of a target "
                                                           "variant (pi)"] == \
            pytest.approx(summary.depth_model.prior)
        for key in ["Depth check", "Two passes", "LowRefBC", "Timings (s)", "Parameters"]:
            assert key in info

    def test_cli_outputs(self, sim_filter_run, tmp_path):
        import subprocess
        outdir, _ = sim_filter_run
        result = subprocess.run(
            ["cleansweep", "inspect", str(outdir / "cleansweep.variants.vcf.gz"),
             str(tmp_path), "-c", str(outdir / "cleansweep.filter.csp"), "--how", "all",
             "--ad-by-method", "--ad-log"], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        for name in ["cleansweep.info.json", "cleansweep.allele_depths.png",
                     "cleansweep.query_depths.png", "cleansweep.background_depths.png"]:
            assert (tmp_path / name).exists(), name
