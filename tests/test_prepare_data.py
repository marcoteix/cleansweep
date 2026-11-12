"""Tests of the prepare file formats (cleansweep.prepare_data) and the interval helpers of
cleansweep.nucmer."""

import joblib
import numpy as np
import pandas as pd
import pytest

from cleansweep.nucmer import (
    background_strain_names, complement_intervals, mask_sequence, merge_intervals,
)
from cleansweep.prepare_data import MARKER_COLUMNS, load_prepare, save_prepare


def _write_fasta(path, contigs):
    with open(path, "w") as handle:
        for name, sequence in contigs.items():
            handle.write(f">{name}\n{sequence}\n")
    return path


def _v1_snps(contig="chr1"):
    """A version 1 marker table (show-snps columns)."""
    return pd.DataFrame({
        "index": [0, 1, 2], "pos": [100, 250, 300], "ref": ["A", ".", "C"],
        "alt": ["G", "T", "T"], "query_pos": [5, 6, 7], "1": 0, "2": 0, "3": 0, "4": 0,
        "5": 0, "6": 0, "ref_id": contig, "query_id": ["bg1", "bg1", "bg2"],
    })


class TestLoadPrepareV1:

    def test_single_contig(self, tmp_path):
        reference = _write_fasta(tmp_path / "ref.fa", {"chr1": "A" * 1000, "bg1": "C" * 50})
        gaps = pd.DataFrame({"end": [200, -1]}, index=pd.Index([1, 600], name="start"))
        joblib.dump({"snps": _v1_snps(), "gaps": gaps, "chrom": ["chr1"]},
                    tmp_path / "v1.swp")

        data = load_prepare(tmp_path / "v1.swp", reference)
        assert data.format_version == 1
        assert data.contigs == {"chr1": 1000}
        assert data.gaps.to_dict("list") == {"contig": ["chr1", "chr1"], "start": [1, 600],
                                             "end": [200, 1000]}
        assert list(data.markers.columns) == MARKER_COLUMNS
        assert data.markers.position.tolist() == [100, 250, 300]
        # The background strain is the background contig
        assert data.markers.background_strain.tolist() == ["bg1", "bg1", "bg2"]
        assert data.has_backgrounds
        assert data.gap_length()["chr1"] == 200 + 401

    def test_without_backgrounds(self, tmp_path):
        reference = _write_fasta(tmp_path / "ref.fa", {"chr1": "A" * 100})
        gaps = pd.DataFrame({"end": [100]}, index=pd.Index([1], name="start"))
        joblib.dump({"snps": pd.DataFrame(columns=_v1_snps().columns), "gaps": gaps,
                     "chrom": ["chr1"]}, tmp_path / "v1.swp")
        data = load_prepare(tmp_path / "v1.swp", reference)
        assert data.markers.empty and not data.has_backgrounds

    def test_multi_contig_rejected(self, tmp_path):
        reference = _write_fasta(tmp_path / "ref.fa", {"c1": "A" * 10, "c2": "C" * 10})
        joblib.dump({"snps": _v1_snps(), "gaps": pd.DataFrame({"end": [-1]}, index=[1]),
                     "chrom": ["c1", "c2"]}, tmp_path / "v1.swp")
        with pytest.raises(ValueError, match="Re-run `cleansweep prepare`"):
            load_prepare(tmp_path / "v1.swp", reference)

    def test_needs_reference(self, tmp_path):
        joblib.dump({"snps": _v1_snps(), "gaps": pd.DataFrame({"end": [-1]}, index=[1]),
                     "chrom": ["chr1"]}, tmp_path / "v1.swp")
        with pytest.raises(ValueError, match="reference FASTA"):
            load_prepare(tmp_path / "v1.swp")

    def test_not_a_prepare_file(self, tmp_path):
        joblib.dump([1, 2, 3], tmp_path / "x.swp")
        with pytest.raises(ValueError):
            load_prepare(tmp_path / "x.swp")


class TestPrepareV2:

    def test_round_trip(self, tmp_path):
        markers = pd.DataFrame({
            "contig": ["c1", "c2"], "position": [10, 20], "ref": ["A", "C"], "alt": ["G", "."],
            "background_contig": ["b1", "b2"], "background_strain": ["s1", "s1"],
            "background_position": [1, 2]})
        gaps = pd.DataFrame({"contig": ["c1", "c2"], "start": [1, 5], "end": [5, 30]})
        backgrounds = pd.DataFrame({"strain": ["s1", "s1"], "fasta": ["s1.fa", "s1.fa"],
                                    "contig": ["b1", "b2"], "length": [100, 200]})
        save_prepare(tmp_path / "v2.swp", {"c1": 50, "c2": 30}, markers, gaps, backgrounds,
                     {"min_identity": 0.95, "min_length": 150})

        data = load_prepare(tmp_path / "v2.swp")
        assert data.format_version == 2
        assert data.contigs == {"c1": 50, "c2": 30}
        pd.testing.assert_frame_equal(data.markers, markers[MARKER_COLUMNS])
        assert data.gaps.to_dict("list") == gaps.to_dict("list")
        assert data.has_backgrounds and data.background_strains == ["s1"]
        assert data.parameters["min_length"] == 150

        # The legacy keys are still there for readers of version 1
        content = joblib.load(tmp_path / "v2.swp")
        assert content["chrom"] == ["c1", "c2"]
        assert content["snps"].pos.tolist() == [10, 20]

    def test_unknown_version(self, tmp_path):
        joblib.dump({"format_version": 99}, tmp_path / "v99.swp")
        with pytest.raises(ValueError, match="version 99"):
            load_prepare(tmp_path / "v99.swp")


class TestIntervals:

    def test_merge(self):
        assert merge_intervals([(10, 20), (1, 5), (6, 8), (15, 30)]) == [(1, 8), (10, 30)]
        assert merge_intervals([]) == []

    def test_complement(self):
        assert complement_intervals([(3, 4), (8, 10)], 12) == [(1, 2), (5, 7), (11, 12)]
        assert complement_intervals([(1, 12)], 12) == []
        assert complement_intervals([], 5) == [(1, 5)]
        assert complement_intervals([(1, 3)], 3) == []

    def test_mask_sequence(self):
        # Every aligned base is cut out, and no other base (the off-by-one of CleanSweep
        # 1.0 dropped the first base and kept each alignment's first aligned base)
        assert mask_sequence("ABCDEFGHIJ", [(3, 4), (8, 8)]) == "ABEFGIJ"
        assert mask_sequence("ABCDEFGHIJ", [(1, 2)]) == "CDEFGHIJ"
        assert mask_sequence("ABC", [(1, 3)]) == ""

    def test_strain_names(self):
        assert background_strain_names(["a/x.fa", "b/x.fa.gz", "y.fasta", "z.fna"]) == \
            ["x", "x.2", "y", "z"]
