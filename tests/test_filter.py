"""Tests of cleansweep.filter: FILTER/GT rules, LowRefBC, and the pipeline end to end."""

import numpy as np
import pandas as pd
import pytest

from cleansweep.estimator import SiteEstimate
from cleansweep.filter import (
    CleanSweepFilter, FilterParameters, call_site, top_alt, with_filtered_depths,
)
from cleansweep.prepare_data import save_prepare
from cleansweep.vcf import read_variants
from conftest import HAS_BCFTOOLS

MIN_DEPTH, MIN_REF_BC = 10, 20


def linkage(predicted, status="ok", ref="A"):
    return SiteEstimate(contig="c", position=1, ref=ref, method="LINKAGE", status=status,
                        predicted=predicted)


def depth(alt_estimates, predicted, status="ok", ref="A"):
    return SiteEstimate(contig="c", position=1, ref=ref, method="DEPTH", status=status,
                        alt_estimates=alt_estimates, predicted=predicted)


def lines(call):
    return {alt: (filter_value, gt) for alt, filter_value, gt in call.lines}


class TestTopAlt:

    def test_most_reads(self):
        assert top_alt({"G": 30, "T": 12}) == "G"

    def test_ties_in_acgt_order(self):
        assert top_alt({"T": 20, "C": 20, "G": 20}) == "C"


class TestCallSite:

    def test_low_coverage(self):
        call = call_site("LINKAGE", "A", {"G": 9}, depth=9, ref_depth=0,
                         estimate=linkage({"G"}), min_depth=MIN_DEPTH, min_ref_bc=MIN_REF_BC)
        assert lines(call) == {"G": ("LowCov", ".")} and call.carried is None

    def test_pass_and_fail(self):
        call = call_site("LINKAGE", "A", {"G": 40, "T": 15}, 100, 45, linkage({"A", "G"}),
                         MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("PASS", "1"), "T": ("FAIL", "0")}
        assert call.carried == {"A", "G"} and not call.low_ref_bc

    def test_called_allele_without_candidate_row(self):
        call = call_site("LINKAGE", "A", {"G": 40}, 100, 45, linkage({"G", "C"}), MIN_DEPTH,
                         MIN_REF_BC)
        assert lines(call) == {"C": ("PASS", "1"), "G": ("PASS", "1")}

    def test_linkage_no_call(self):
        call = call_site("LINKAGE", "A", {"G": 40}, 100, 45, linkage(None, status="NoCall"),
                         MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("NoCall", ".")} and call.carried is None

    def test_marker_site(self):
        call = call_site("MARKER", "A", {"G": 40}, 100, 45, None, MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("RefVar", "0")} and call.carried == {"A"}

    def test_depth_low_mq(self):
        call = call_site("DEPTH", "A", {"G": 40}, 100, 45, depth({}, None, status="LowMQ"),
                         MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("LowMQ", ".")}

    def test_depth_partial_no_call(self):
        estimate = depth({"G": pd.DataFrame(), "T": None}, {"A"})
        call = call_site("DEPTH", "A", {"G": 40, "T": 30}, 120, 45, estimate, MIN_DEPTH,
                         MIN_REF_BC)
        assert lines(call) == {"G": ("FAIL", "0"), "T": ("NoCall", ".")}
        assert call.carried == {"A"}

    # --- LowRefBC (brief §7.3): every branch ---

    def test_low_ref_bc_estimator_call(self):
        call = call_site("LINKAGE", "A", {"G": 60, "T": 15}, 80, 5, linkage({"A", "G"}),
                         MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("LowRefBC", "1"), "T": ("FAIL", "0")}
        # The reference allele is not in TA
        assert call.carried == {"G"} and call.low_ref_bc and not call.top_alt_called

    def test_low_ref_bc_reference_only_calls_top_alt(self):
        call = call_site("DEPTH", "A", {"G": 60, "T": 15}, 80, 5,
                         depth({"G": pd.DataFrame(), "T": pd.DataFrame()}, {"A"}),
                         MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("LowRefBC", "1"), "T": ("FAIL", "0")}
        assert call.carried == {"G"} and call.top_alt_called

    def test_low_ref_bc_no_estimate_calls_top_alt(self):
        call = call_site("LINKAGE", "A", {"G": 20, "T": 20}, 45, 5,
                         linkage(None, status="NoCall"), MIN_DEPTH, MIN_REF_BC)
        # Ties: G before T. The other line keeps NoCall but gets GT 0 (the site is decided)
        assert lines(call) == {"G": ("LowRefBC", "1"), "T": ("NoCall", "0")}

    def test_low_ref_bc_low_mq(self):
        call = call_site("DEPTH", "A", {"G": 40}, 45, 5, depth({}, None, status="LowMQ"),
                         MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("LowRefBC", "1")}

    def test_low_ref_bc_marker_site(self):
        call = call_site("MARKER", "A", {"G": 50, "C": 12}, 70, 8, None, MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"C": ("RefVar", "0"), "G": ("LowRefBC", "1")}
        assert call.carried == {"G"}

    def test_low_ref_bc_multiallelic(self):
        call = call_site("LINKAGE", "A", {"G": 30, "T": 30}, 65, 5, linkage({"G", "T"}),
                         MIN_DEPTH, MIN_REF_BC)
        assert lines(call) == {"G": ("LowRefBC", "1"), "T": ("LowRefBC", "1")}
        assert call.carried == {"G", "T"}


def test_with_filtered_depths():
    alleles = pd.DataFrame({"contig": ["c", "c", "d"], "position": [5, 9, 5],
                            "ref_allele": ["A", "N", "C"], "alt_allele": ["G", "T", "A"]})
    counts = pd.DataFrame([[10, 0, 3, 0, 1], [0, 0, 0, 7, 2]],
                          index=pd.MultiIndex.from_tuples([("c", 5), ("c", 9)]),
                          columns=["A", "C", "G", "T", "other"])
    result = with_filtered_depths(alleles, counts)
    assert result.filtered_ref_depth.tolist()[:2] == [10, 2]       # N counts as "other"
    assert result.filtered_alt_depth.tolist()[:2] == [3, 7]
    assert result.filtered_depth.tolist()[:2] == [14, 9]
    assert result.iloc[2][["filtered_ref_depth", "filtered_alt_depth"]].isna().all()


@pytest.mark.skipif(not HAS_BCFTOOLS, reason="bcftools not available")
class TestEndToEnd:

    @pytest.fixture(scope="class")
    def variants(self, sim_filter_run):
        outdir, _ = sim_filter_run
        return read_variants(outdir / "cleansweep.variants.vcf.gz")

    def _line(self, variants, sim_sample, name):
        contig, position, ref, alt = sim_sample.truth[name]
        rows = variants[(variants.chrom == contig) & (variants.pos == position)]
        return rows[rows.alt == alt].iloc[0]

    @pytest.mark.parametrize("name, method, filter_value, gt", [
        ("linkage_variant", "LINKAGE", "PASS", "1"),
        ("linkage_neighbour", "LINKAGE", "PASS", "1"),
        ("linkage_multi", "LINKAGE", "PASS", "1"),
        ("linkage_background", "LINKAGE", "FAIL", "0"),
        ("depth_variant", "DEPTH", "PASS", "1"),
        ("depth_background", "DEPTH", "FAIL", "0"),
        ("gap_variant", "DEPTH", "LowRefBC", "1"),
        ("contig2_variant", "DEPTH", "LowRefBC", "1"),
    ])
    def test_planted_sites(self, variants, sim_sample, name, method, filter_value, gt):
        line = self._line(variants, sim_sample, name)
        assert (line.METHOD, line["filter"], line["gt"]) == (method, filter_value, gt)

    def test_multiallelic_site(self, variants, sim_sample):
        line = self._line(variants, sim_sample, "linkage_multi")
        _, _, ref, alt = sim_sample.truth["linkage_multi"]
        assert line.MULTI and set(line.TA.split(",")) == {ref, alt}
        assert line.MLOD > 0 and 0.1 < line.AF < 0.9 and line.AF + line.RAF == pytest.approx(1)

    def test_two_passes_exclude_called_neighbour(self, variants, sim_sample, sim_filter_run):
        # T1:8000 and T1:8300 are both called, and each is left out of the other's
        # likelihoods in pass 2
        for name in ("linkage_variant", "linkage_neighbour"):
            assert self._line(variants, sim_sample, name).EXCL >= 1
        counts = sim_filter_run[1].counts["two_passes"]
        assert counts["pass2_sites"] >= 2 and counts["called_positions"] >= 6

    def test_marker_sites(self, variants, sim_sample):
        marker_lines = variants[variants.METHOD == "MARKER"]
        assert len(marker_lines) > 100
        assert set(marker_lines["filter"]) == {"RefVar"} and marker_lines.MARKERSITE.all()
        assert (marker_lines.TA == marker_lines.ref).all()

    def test_every_covered_position(self, variants, sim_sample):
        # One line per covered position, plus one per extra candidate alt
        positions = variants[["chrom", "pos"]].drop_duplicates()
        assert len(positions) >= 0.99 * sum(sim_sample.contigs.values())
        no_candidates = variants[variants.METHOD.isna()]
        assert set(no_candidates["filter"]) <= {"LowAltBC", "LowCov"}
        assert (no_candidates.loc[no_candidates["filter"] == "LowCov", "gt"] == ".").all()

    def test_gt_matches_filter(self, variants):
        is_call = variants["filter"].isin(["PASS", "LowRefBC"])
        assert (variants.loc[is_call, "gt"] == "1").all()
        assert (variants.loc[~is_call, "gt"] != "1").all()

    def test_summary(self, sim_filter_run):
        _, summary = sim_filter_run
        assert summary.coverage.mean == pytest.approx(50, rel=0.15)
        assert summary.depth_model.mode == "kde" and summary.depth_model.prior is not None
        assert summary.counts["sites_per_method"]["LINKAGE"] > 0
        assert summary.counts["low_ref_bc_sites"] == 2
        assert set(summary.timings) == {"mpileup", "coverage_fit", "filtered_counts",
                                        "prior_fit", "pass1", "pass2", "writing"}
        assert not (sim_filter_run[0] / "tmp").exists()

    def test_reproducible_with_threads(self, sim_sample, sim_filter_run, tmp_path):
        outdir, _ = sim_filter_run
        CleanSweepFilter(FilterParameters(threads=3)).run(sim_sample.bam, sim_sample.prepare,
                                                         tmp_path, command="pytest")
        one = read_variants(outdir / "cleansweep.variants.vcf.gz")
        three = read_variants(tmp_path / "cleansweep.variants.vcf.gz")
        pd.testing.assert_frame_equal(one, three)


@pytest.mark.skipif(not HAS_BCFTOOLS, reason="bcftools not available")
class TestEdgeCases:

    def test_target_only_depth_model(self, sim_sample, tmp_path):
        """Prepare without background references: the KDE term is left out."""
        prepare = tmp_path / "target_only.swp"
        save_prepare(prepare, sim_sample.contigs, sim_sample.markers.iloc[:0],
                     pd.DataFrame({"contig": ["T1", "T2"], "start": [1, 1],
                                   "end": [20_000, 5_000]}),
                     pd.DataFrame(columns=["strain", "fasta", "contig", "length"]))
        summary = CleanSweepFilter().run(sim_sample.bam, prepare, tmp_path / "out",
                                         reference=sim_sample.reference, command="pytest")
        assert summary.depth_model.mode == "target_only"
        assert summary.counts["sites_per_method"]["LINKAGE"] == 0

    def test_kde_unavailable(self, sim_sample, tmp_path):
        """Backgrounds, but no marker site with enough reads: no call without markers."""
        prepare = tmp_path / "far_markers.swp"
        markers = sim_sample.markers.iloc[:1].assign(position=19_990)
        save_prepare(prepare, sim_sample.contigs, markers,
                     pd.DataFrame({"contig": ["T1", "T2"], "start": [1, 1],
                                   "end": [4000, 5_000]}),
                     pd.DataFrame([("bgA", "bgA.fa", "B1", 3000)],
                                  columns=["strain", "fasta", "contig", "length"]))
        summary = CleanSweepFilter().run(sim_sample.bam, prepare, tmp_path / "out",
                                         reference=sim_sample.reference, command="pytest")
        assert summary.depth_model.mode == "unavailable"
        assert any("background alleles" in warning for warning in summary.warnings)
        variants = read_variants(tmp_path / "out" / "cleansweep.variants.vcf.gz",
                                 include='INFO/METHOD="DEPTH"')
        # RD >= 20 sites get NoCall; RD < 20 sites are rescued by LowRefBC
        assert set(variants["filter"]) <= {"NoCall", "LowRefBC", "LowMQ"}

    def test_no_gaps_fails(self, sim_sample, tmp_path):
        prepare = tmp_path / "no_gaps.swp"
        save_prepare(prepare, sim_sample.contigs, sim_sample.markers,
                     pd.DataFrame(columns=["contig", "start", "end"]),
                     pd.DataFrame([("bgA", "bgA.fa", "B1", 3000)],
                                  columns=["strain", "fasta", "contig", "length"]))
        with pytest.raises(ValueError, match="no gaps"):
            CleanSweepFilter().run(sim_sample.bam, prepare, tmp_path / "out",
                                   reference=sim_sample.reference, command="pytest")

    def test_variants_only(self, sim_sample, tmp_path):
        CleanSweepFilter().run(sim_sample.bam, sim_sample.prepare, tmp_path,
                               variants_only=True, command="pytest")
        variants = read_variants(tmp_path / "cleansweep.variants.vcf.gz")
        assert variants.METHOD.notna().all()
