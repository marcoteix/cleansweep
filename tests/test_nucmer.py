"""Tests for building the CleanSweep reference (cleansweep.nucmer)."""
import shutil
import subprocess

import joblib
import numpy as np
import pandas as pd
import pytest
from Bio import SeqIO

from cleansweep.nucmer import NUCMER_COORDS_HEADER, NucmerAlignment


def coords(rows, ref="target", query="background", ref_len=100, query_len=100):
    """Alignment table like read_coords() returns, from (ref_start, ref_end, query_start, query_end)."""
    return pd.DataFrame(
        [
            [rs, re_, qs, qe, abs(re_ - rs) + 1, abs(qe - qs) + 1, 99.0, ref_len, query_len, ref, query]
            for rs, re_, qs, qe in rows
        ],
        columns=NUCMER_COORDS_HEADER,
    )


@pytest.fixture
def aligner():
    return NucmerAlignment(min_identity=0.95, min_length=5)


class TestGetMaskLimits:

    def test_keeps_both_sides_of_one_alignment(self, aligner):
        assert aligner.get_mask_limits(coords([(1, 21, 20, 40)])) == [(1, 19), (41, 100)]

    def test_two_alignments(self, aligner):
        limits = aligner.get_mask_limits(coords([(1, 21, 20, 40), (30, 40, 60, 70)]))
        assert limits == [(1, 19), (41, 59), (71, 100)]

    def test_overlapping_and_nested_alignments(self, aligner):
        limits = aligner.get_mask_limits(
            coords([(1, 21, 20, 40), (1, 21, 30, 50), (1, 5, 32, 36)])
        )
        assert limits == [(1, 19), (51, 100)]

    def test_reverse_strand_alignment(self, aligner):
        assert aligner.get_mask_limits(coords([(1, 21, 40, 20)])) == [(1, 19), (41, 100)]

    def test_alignment_at_both_ends(self, aligner):
        assert aligner.get_mask_limits(coords([(1, 10, 1, 10), (1, 10, 91, 100)])) == [(11, 90)]

    def test_fully_aligned_sequence(self, aligner):
        assert aligner.get_mask_limits(coords([(1, 100, 1, 100)])) == []

    def test_no_alignments(self, aligner):
        assert aligner.get_mask_limits(coords([])) == [(1, -1)]

    def test_ignores_short_and_low_identity_alignments(self, aligner):
        table = coords([(1, 3, 20, 22), (1, 21, 60, 80)])
        table.loc[1, "pct_identity"] = 80.0
        assert aligner.get_mask_limits(table) == [(1, 100)]

    def test_invert_uses_target_coordinates(self, aligner):
        table = coords([(11, 30, 50, 69)], ref_len=200)
        assert aligner.get_mask_limits(table, invert=True) == [(1, 10), (31, 200)]


class TestMaskString:

    def test_one_based_inclusive(self, aligner):
        assert aligner.mask_string("ABCDEFGHIJ", [(1, 2), (5, 5), (9, -1)]) == "ABEIJ"

    def test_matches_get_mask_limits(self, aligner):
        sequence = "".join(str(i % 10) for i in range(1, 101))
        limits = aligner.get_mask_limits(coords([(1, 21, 20, 40)]))
        assert aligner.mask_string(sequence, limits) == sequence[:19] + sequence[40:]


class TestMask:

    def test_masks_each_contig_with_its_own_alignments(self, aligner, tmp_path):
        fasta = tmp_path / "background.fa"
        fasta.write_text(">contigA\n" + "A" * 100 + "\n>contigB\n" + "C" * 50 + "\n")
        table = coords([(1, 21, 20, 40)], query="contigA")

        out = tmp_path / "masked.fa"
        with open(out, "w") as handle:
            aligner.mask(table, fasta, "contigA", handle)
            aligner.mask(table, fasta, "contigB", handle)

        lengths = {r.id: len(r.seq) for r in SeqIO.parse(out, "fasta")}
        assert lengths == {"contigA": 79, "contigB": 50}

    def test_fully_shared_contig_is_not_written(self, aligner, tmp_path):
        fasta = tmp_path / "background.fa"
        fasta.write_text(">contigA\n" + "A" * 100 + "\n")
        out = tmp_path / "masked.fa"
        with open(out, "w") as handle:
            aligner.mask(coords([(1, 100, 1, 100)], query="contigA"), fasta, "contigA", handle)
        assert out.read_text() == ""

    def test_unknown_contig_raises(self, aligner, tmp_path):
        fasta = tmp_path / "background.fa"
        fasta.write_text(">contigA\nACGT\n")
        with pytest.raises(RuntimeError):
            aligner.mask(coords([]), fasta, "contigZ", tmp_path / "out.fa")


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    """`cleansweep prepare` with a background genome that shares a known region with the target."""
    rng = np.random.default_rng(99)

    def random_sequence(n):
        return "".join(rng.choice(list("ACGT"), size=n))

    target = random_sequence(10_000)
    # The first background contig shares target positions 3001-6000; the second shares nothing
    background_a = random_sequence(4_000) + target[3000:6000] + random_sequence(3_000)
    background_b = random_sequence(2_000)

    tmp = tmp_path_factory.mktemp("prepare")
    (tmp / "target.fa").write_text(f">target\n{target}\n")
    (tmp / "background.fa").write_text(f">bgA\n{background_a}\n>bgB\n{background_b}\n")

    rc = subprocess.run(
        [
            "cleansweep", "prepare", str(tmp / "target.fa"),
            "--background", str(tmp / "background.fa"),
            "-o", str(tmp / "out"), "-mi", "0.95", "-ml", "150",
        ],
        capture_output=True,
    )
    assert rc.returncode == 0, rc.stderr.decode()
    return tmp / "out"


@pytest.mark.skipif(shutil.which("nucmer") is None, reason="nucmer not available")
class TestPrepare:
    """End to end, with a background genome that shares a known region with the target."""

    def test_reference_has_target_and_masked_background(self, prepared):
        lengths = {
            r.id: len(r.seq) for r in SeqIO.parse(prepared / "cleansweep.reference.fa", "fasta")
        }
        assert lengths["target"] == 10_000
        # About 3 kb removed from bgA (random flanks may extend the alignment slightly)
        assert 6_980 <= lengths["bgA"] <= 7_000
        assert lengths["bgB"] == 2_000

    def test_gaps_exclude_the_shared_region(self, prepared):
        prepare = joblib.load(prepared / "cleansweep.prepare.swp")
        gaps = prepare["gaps"].reset_index()

        assert prepare["chrom"] == ["target"]
        assert len(gaps) == 2
        assert gaps.start.iloc[0] == 1 and 2_990 <= gaps.end.iloc[0] <= 3_000
        assert 6_001 <= gaps.start.iloc[1] <= 6_010 and gaps.end.iloc[1] == 10_000
