"""Tests of cleansweep.markers: markers near positions, marker sites and background sites."""

import numpy as np
import pandas as pd
import pytest

from cleansweep.markers import MarkerIndex, background_sites, nearby_positions


def prototype_background_sites(positions, n_sites, block_size=5000, random_state=None):
    """The prototype's (script 7's) single-contig background_sites, for comparison."""
    positions = np.unique(np.asarray(positions, dtype=np.int64))
    if n_sites <= 0 or n_sites >= len(positions):
        return positions
    blocks, block_of_site = np.unique((positions - 1) // block_size, return_inverse=True)
    block_rank = np.empty(len(blocks), dtype=np.int64)
    block_rank[np.random.default_rng(random_state).permutation(len(blocks))] = \
        np.arange(len(blocks))
    order = np.lexsort((positions, block_rank[block_of_site]))
    return np.sort(positions[order[:n_sites]])


@pytest.fixture
def marker_sites():
    rng = np.random.default_rng(5)
    positions = np.unique(rng.integers(1, 200_000, size=3000))
    # Every site given twice (as for two alt alleles)
    return pd.DataFrame({"contig": "c", "position": np.repeat(positions, 2)})


class TestBackgroundSites:

    def test_exactly_n_sites(self, marker_sites):
        drawn = background_sites(marker_sites, 500, random_state=23)
        assert len(drawn) == 500 and not drawn.duplicated().any()

    def test_matches_prototype(self, marker_sites):
        drawn = background_sites(marker_sites, 777, random_state=23)
        expected = prototype_background_sites(marker_sites.position, 777, random_state=23)
        assert drawn.position.tolist() == expected.tolist()

    def test_whole_blocks_but_the_last(self, marker_sites):
        drawn = background_sites(marker_sites, 500, random_state=23)
        all_sites = marker_sites.drop_duplicates()
        drawn_blocks = (drawn.position - 1) // 5000
        incomplete = 0
        for block in drawn_blocks.unique():
            in_block = all_sites[(all_sites.position - 1) // 5000 == block]
            if (drawn_blocks == block).sum() < len(in_block):
                incomplete += 1
        assert incomplete <= 1

    def test_reproducible(self, marker_sites):
        a = background_sites(marker_sites, 300, random_state=1)
        b = background_sites(marker_sites, 300, random_state=1)
        c = background_sites(marker_sites, 300, random_state=2)
        assert a.equals(b) and not a.equals(c)

    @pytest.mark.parametrize("n_sites", [0, 3000, 10_000])
    def test_every_site(self, marker_sites, n_sites):
        drawn = background_sites(marker_sites, n_sites, random_state=1)
        if n_sites == 3000 and len(marker_sites.drop_duplicates()) > 3000:
            pytest.skip("fewer than 3000 sites expected")
        assert len(drawn) == len(marker_sites.drop_duplicates())

    def test_blocks_per_contig(self):
        # Two contigs with sites in the same bins: the blocks are (contig, bin) pairs
        sites = pd.DataFrame({"contig": ["a"] * 10 + ["b"] * 10,
                              "position": list(range(1, 11)) + list(range(1, 11))})
        drawn = background_sites(sites, 10, block_size=5000, random_state=4)
        assert len(drawn) == 10
        assert drawn.contig.nunique() == 1          # one whole block, from one contig


class TestMarkerIndex:

    @pytest.fixture
    def index(self):
        markers = pd.DataFrame({
            "contig": ["c", "c", "c", "c", "d"],
            "position": [1000, 1200, 1200, 3000, 1000],
            "ref": ["A", "C", "C", ".", "G"],
            "alt": ["G", "T", "A", "T", "A"],
            "background_strain": ["s2", "s1", "s2", "s1", "s1"],
        })
        return MarkerIndex(markers, window=1000)

    def test_nearby_snp_markers(self, index):
        nearby = index.nearby_snp_markers("c", 1500)
        assert nearby.index.tolist() == [1000, 1200, 1200]
        # Order of the prepare file is kept: s2 appears first
        assert list(pd.unique(nearby.background_strain)) == ["s2", "s1"]
        # The indel marker at 3000 is not a SNP marker
        assert index.nearby_snp_markers("c", 3000).empty
        assert index.nearby_snp_markers("missing", 1).empty

    def test_has_nearby_markers(self, index):
        assert index.has_nearby_markers("c", [500, 1700, 1701, 3000]).tolist() == \
            [True, True, False, False]
        assert index.has_nearby_markers("d", [1500]).tolist() == [True]

    def test_nearby_counts(self, index):
        n_positions, n_strains = index.nearby_counts("c", [1100, 700, 5000])
        assert n_positions.tolist() == [2, 2, 0]
        assert n_strains.tolist() == [2, 2, 0]

    def test_marker_sites_include_indels(self, index):
        assert index.is_marker_site("c", [1000, 3000, 1001]).tolist() == [True, True, False]


def test_nearby_positions():
    positions = np.array([10, 100, 500, 600, 2000])
    assert nearby_positions(positions, 500, 400).tolist() == [100, 600]
    assert nearby_positions(positions, 50, 10).tolist() == []
