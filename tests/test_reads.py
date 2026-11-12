"""Tests of cleansweep.reads: the read rules, and exact vectorized read counts."""

import numpy as np
import pandas as pd
import pysam
import pytest

from cleansweep.reads import (
    ReadFilters, aligned_bases, bam_sample_name, check_bam, concatenated_ranges,
    filtered_base_counts, get_window_alignments, interval_difference, md_aligned_length,
    mean_mapping_quality, window_reads,
)


class TestHelpers:

    @pytest.mark.parametrize("md, expected", [
        ("100", 100), ("65T84", 150), ("0A10", 11), ("10^AC5", 15), ("10^AC0T5", 16), ("0", 0),
    ])
    def test_md_aligned_length(self, md, expected):
        assert md_aligned_length(md) == expected

    def test_concatenated_ranges(self):
        assert concatenated_ranges([5, 0], [2, 3]).tolist() == [5, 6, 0, 1, 2]
        assert concatenated_ranges([3, 7, 1], [0, 2, 1]).tolist() == [7, 8, 1]
        assert concatenated_ranges([], []).tolist() == []

    @pytest.mark.parametrize("start, end, covered, expected", [
        (1, 10, [], [(1, 10)]),
        (1, 10, [(3, 4)], [(1, 2), (5, 10)]),
        (1, 10, [(0, 20)], []),
        (1, 10, [(8, 12), (1, 2)], [(3, 7)]),
        (1, 10, [(3, 5), (4, 6)], [(1, 2), (7, 10)]),
        (5, 5, [(1, 4)], [(5, 5)]),
    ])
    def test_interval_difference(self, start, end, covered, expected):
        assert interval_difference(start, end, covered) == expected


class TestAlignedBases:

    def _segment(self, cigar, sequence, md, start=10):
        header = pysam.AlignmentHeader.from_dict({"SQ": [{"SN": "c", "LN": 1000}]})
        segment = pysam.AlignedSegment(header)
        segment.query_name = "r"
        segment.reference_id = 0
        segment.reference_start = start
        segment.cigarstring = cigar
        segment.query_sequence = sequence
        segment.query_qualities = pysam.qualitystring_to_array("I" * len(sequence))
        if md is not None:
            segment.set_tag("MD", md)
        return segment

    def test_mismatch_and_deletion(self):
        # Reference (0-based 10..): ACGTA CC GTAC; read has a mismatch at its 2nd base and a
        # 2-base deletion after the 5th
        read = self._segment("2S5M2D4M", "NNAGGTAGTAC", "1C3^CC4")
        positions, bases, ref_bases, phred = aligned_bases(read)
        assert positions.tolist() == [11, 12, 13, 14, 15, 18, 19, 20, 21]
        assert "".join(map(chr, bases)) == "AGGTAGTAC"
        assert "".join(map(chr, ref_bases)) == "ACGTAGTAC"
        assert (phred == 40).all()

    def test_insertion(self):
        read = self._segment("3M2I3M", "ACGTTACG", "6")
        positions, bases, _, _ = aligned_bases(read)
        assert positions.tolist() == [11, 12, 13, 14, 15, 16]
        assert "".join(map(chr, bases)) == "ACGACG"

    @pytest.mark.parametrize("md", [None, "5", "7"])
    def test_unusable_md(self, md):
        assert aligned_bases(self._segment("6M", "ACGTAC", md)) is None


class TestWindowReads:

    def test_mates_counted_once(self, edge_bam):
        bam, reference = edge_bam
        pileups = get_window_alignments(bam, "E1", 600, window=1000, min_base_quality=0)
        assert not pileups.index.duplicated().any()

    def test_skipped_alignments(self, edge_bam):
        bam, _ = edge_bam
        reads = get_window_alignments(bam, "E1", 330, window=100, min_base_quality=0) \
            .index.get_level_values("read")
        assert not any(name.startswith("skip_") for name in reads)

    def test_alignment_without_md_gives_no_bases(self, edge_bam):
        bam, _ = edge_bam
        reads = get_window_alignments(bam, "E1", 430, window=100, min_base_quality=0) \
            .index.get_level_values("read")
        assert "no_md" not in set(reads) and "bad_md" not in set(reads)

    def test_low_quality_base_at_position(self, edge_bam):
        bam, _ = edge_bam
        high = get_window_alignments(bam, "E1", 500, window=200, min_base_quality=30)
        low = get_window_alignments(bam, "E1", 500, window=200, min_base_quality=0)
        n_high = len(high.xs(500, level="position")) if not high.empty else 0
        assert n_high < len(low.xs(500, level="position"))

    def test_filter_reads_mapq_and_soft_clips(self, edge_bam):
        bam, _ = edge_bam
        filters = ReadFilters(window=1000, min_base_quality=0, min_mapping_quality=1,
                              max_soft_clipped=0)
        kept = window_reads(bam, "E1", 600, filters)
        assert (kept.groupby(level="read").mapping_quality.min() >= 1).all()
        assert (kept.soft_clipped == 0).all()

    def test_mean_mapping_quality(self, edge_bam):
        bam, _ = edge_bam
        assert 0 < mean_mapping_quality(bam, "E1", 600) <= 60
        assert np.isnan(mean_mapping_quality(bam, "E2", 10_000))


@pytest.mark.parametrize("filters", [
    ReadFilters(),
    ReadFilters(window=100, max_soft_clipped=5, min_base_quality=30),
    ReadFilters(min_mapping_quality=0, max_soft_clipped=None),
    ReadFilters(min_mapping_quality=30, max_soft_clipped=20),
], ids=["defaults", "window100-softclip5-bq30", "filters-off", "mapq30-softclip20"])
def test_filtered_counts_are_exact(edge_bam, filters):
    """filtered_base_counts equals get_window_alignments + filter_reads at every position."""
    bam, reference = edge_bam
    for contig, sequence in reference.items():
        positions = np.arange(1, len(sequence) + 1)
        fast = filtered_base_counts(bam, pd.DataFrame({"contig": contig, "position": positions}),
                                    filters, max_chunk_span=300, batch_size=64)
        for position in positions:
            pileups = window_reads(bam, contig, int(position), filters)
            if pileups.empty:
                slow = [0] * 5
            else:
                bases = pileups.xs(position, level="position").base
                slow = [int((bases == base).sum()) for base in "ACGT"] \
                    + [int((~bases.isin(list("ACGT"))).sum())]
            assert fast.loc[(contig, position)].tolist() == slow, (contig, position)


def test_filtered_counts_order_and_duplicates(edge_bam):
    bam, _ = edge_bam
    sites = pd.DataFrame({"contig": ["E2", "E1", "E1"], "position": [50, 700, 100]})
    counts = filtered_base_counts(bam, sites, ReadFilters(), threads=2)
    assert list(counts.index) == [("E2", 50), ("E1", 700), ("E1", 100)]
    with pytest.raises(ValueError):
        filtered_base_counts(bam, pd.concat([sites, sites]), ReadFilters())


class TestBamChecks:

    def test_check_bam_ok(self, edge_bam):
        bam, reference = edge_bam
        check_bam(bam, {name: len(seq) for name, seq in reference.items()})

    def test_wrong_contig_and_length(self, edge_bam):
        bam, reference = edge_bam
        with pytest.raises(ValueError, match="not in the BAM"):
            check_bam(bam, {"missing": 10})
        with pytest.raises(ValueError, match="bp long"):
            check_bam(bam, {"E1": 5})

    def test_no_md_tags(self, tmp_path):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent))
        from synthetic import Alignment, write_bam

        reference = {"c": "ACGT" * 50}
        bam = write_bam(tmp_path / "nomd.bam", reference, [
            Alignment("r", "c", 0, [("M", 20)], reference["c"][:20], [30] * 20, 0, md=None)])
        with pytest.raises(ValueError, match="samtools calmd"):
            check_bam(bam, {"c": 200})

    def test_sample_name(self, sim_sample, tmp_path):
        assert bam_sample_name(sim_sample.bam) is None
