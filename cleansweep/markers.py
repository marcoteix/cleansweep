"""
Markers near a position, and marker sites.

A marker is a difference between the target reference and a background reference (see
:mod:`cleansweep.prepare_data`). Two kinds of positions matter:

- A **marker site** is a position of the target with any marker, SNP or indel. The target is
  predicted to carry the reference allele there: its alt alleles are attributed to background
  strains.
- A position has **nearby markers** if at least one SNP marker lies within ±window // 2 of it.
  Only SNP markers (a base on both sides) are used to tell which strain a read comes from:
  the read likelihoods ignore indel markers, so a strain whose only nearby markers are indels
  would have the target's likelihood for every read and would take reads from it at random.

:class:`MarkerIndex` answers these questions per target contig, keeping the markers in the
order of the prepare file. That order decides the order of the background strains in the read
assignment, which only matters for exact ties but is kept to reproduce the prototype.
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


class MarkerIndex:
    """
    The markers of each target contig, indexed for fast lookups around positions.

    Parameters
    ----------
    markers : pandas.DataFrame
        Markers with columns ``contig``, ``position``, ``ref``, ``alt`` and
        ``background_strain`` (e.g., :attr:`PrepareData.markers`).
    window : int
        Full width of the window around a position, in bp. SNP markers within window // 2 of
        a position are its nearby markers. Defaults to 1000.
    """

    def __init__(self, markers: pd.DataFrame, window: int = 1000):
        self.window = window
        self.half_window = window // 2

        is_snp = (markers["ref"] != ".") & (markers["alt"] != ".")

        # Per contig: the SNP markers (indexed by position, in the order of the prepare file),
        # their sorted positions, and the sorted unique positions of every marker
        self._snps: Dict[str, pd.DataFrame] = {}
        self._snp_positions: Dict[str, np.ndarray] = {}
        self._snp_position_strains: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        self._marker_sites: Dict[str, np.ndarray] = {}

        for contig, contig_markers in markers.groupby("contig", sort=False):
            contig = str(contig)
            self._marker_sites[contig] = np.unique(contig_markers["position"].to_numpy(np.int64))

            snps = contig_markers[is_snp.loc[contig_markers.index]]
            snps = snps.set_index("position")[["ref", "alt", "background_strain"]]
            self._snps[contig] = snps
            self._snp_positions[contig] = np.sort(snps.index.to_numpy(dtype=np.int64))

            # Distinct (position, strain) pairs, sorted by position, to count strains near a
            # position
            pairs = snps.reset_index()[["position", "background_strain"]].drop_duplicates() \
                .sort_values("position", kind="stable")
            self._snp_position_strains[contig] = (pairs["position"].to_numpy(np.int64),
                                                  pairs["background_strain"].to_numpy())

    def nearby_snp_markers(self, contig: str, position: int) -> pd.DataFrame:
        """
        The SNP markers within ±window // 2 of a position.

        Parameters
        ----------
        contig : str
            Target contig.
        position : int
            1-based position.

        Returns
        -------
        pandas.DataFrame
            Indexed by marker position, with columns ``ref``, ``alt`` and
            ``background_strain``, in the order of the prepare file. Empty if there are none.
        """
        snps = self._snps.get(str(contig))
        if snps is None:
            return pd.DataFrame(columns=["ref", "alt", "background_strain"],
                                index=pd.Index([], name="position", dtype=np.int64))
        is_near = (snps.index >= position - self.half_window) \
            & (snps.index <= position + self.half_window)
        return snps[is_near]

    def has_nearby_markers(self, contig: str, positions: Sequence[int]) -> np.ndarray:
        """
        Whether each position has SNP markers within ±window // 2.

        Parameters
        ----------
        contig : str
            Target contig.
        positions : sequence of int
            1-based positions.

        Returns
        -------
        numpy.ndarray
            Boolean array, one value per position.
        """
        return self.count_nearby_marker_positions(contig, positions) > 0

    def count_nearby_marker_positions(self, contig: str, positions: Sequence[int]) -> np.ndarray:
        """
        Number of SNP markers within ±window // 2 of each position (several strains with a
        marker at the same position count once per marker row).

        Parameters
        ----------
        contig : str
            Target contig.
        positions : sequence of int
            1-based positions.

        Returns
        -------
        numpy.ndarray
            Integer array, one value per position.
        """
        positions = np.asarray(positions, dtype=np.int64)
        marker_positions = self._snp_positions.get(str(contig), np.zeros(0, dtype=np.int64))
        # Number of markers between position - window // 2 and position + window // 2
        return np.searchsorted(marker_positions, positions + self.half_window, side="right") \
            - np.searchsorted(marker_positions, positions - self.half_window, side="left")

    def nearby_counts(
        self,
        contig: str,
        positions: Sequence[int],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        The NMARK and NSTRAIN values of positions: the number of distinct SNP-marker positions,
        and of background strains with SNP markers, within ±window // 2.

        Parameters
        ----------
        contig : str
            Target contig.
        positions : sequence of int
            1-based positions.

        Returns
        -------
        tuple of numpy.ndarray
            (n_marker_positions, n_strains), integer arrays with one value per position.
        """
        positions = np.asarray(positions, dtype=np.int64)
        pair_positions, pair_strains = self._snp_position_strains.get(
            str(contig), (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=object)))
        starts = np.searchsorted(pair_positions, positions - self.half_window, side="left")
        ends = np.searchsorted(pair_positions, positions + self.half_window, side="right")
        n_positions = np.array([len(np.unique(pair_positions[start:end]))
                                for start, end in zip(starts, ends)], dtype=np.int64)
        n_strains = np.array([len(set(pair_strains[start:end]))
                              for start, end in zip(starts, ends)], dtype=np.int64)
        return n_positions, n_strains

    def is_marker_site(self, contig: str, positions: Sequence[int]) -> np.ndarray:
        """
        Whether each position is a marker site (has a marker of any kind, SNP or indel).

        Parameters
        ----------
        contig : str
            Target contig.
        positions : sequence of int
            1-based positions.

        Returns
        -------
        numpy.ndarray
            Boolean array, one value per position.
        """
        sites = self._marker_sites.get(str(contig), np.zeros(0, dtype=np.int64))
        return np.isin(np.asarray(positions, dtype=np.int64), sites)

    def n_marker_sites(self, contig: str) -> int:
        """Number of marker sites (positions with any marker) of a contig."""
        return len(self._marker_sites.get(str(contig), []))

    def n_snp_markers(self, contig: str) -> int:
        """Number of SNP marker rows of a contig."""
        return len(self._snps.get(str(contig), []))


def nearby_positions(
    positions: np.ndarray,
    position: int,
    half_window: int,
) -> np.ndarray:
    """
    The positions within ±half_window of a position, other than the position itself.

    Parameters
    ----------
    positions : numpy.ndarray
        Sorted unique positions (e.g., the positions called in a first pass).
    position : int
        The central position.
    half_window : int
        Maximum distance (included).

    Returns
    -------
    numpy.ndarray
        Sorted positions.
    """
    start = np.searchsorted(positions, position - half_window, side="left")
    end = np.searchsorted(positions, position + half_window, side="right")
    nearby = positions[start:end]
    return nearby[nearby != position]


def background_sites(
    marker_sites: pd.DataFrame,
    n_sites: int,
    block_size: int = 5000,
    random_state: Optional[int] = None,
) -> pd.DataFrame:
    """
    Marker sites drawn at random, in blocks of nearby sites, whose alt allele depths describe
    the depth of background alleles.

    Counting the reads at a position reads every read within the estimator's window around it,
    so sites scattered over the genome would read most of the BAM file. The sites are
    therefore drawn in blocks:

    1. Each contig is split into blocks of ``block_size`` bp: positions 1 to block_size, then
       block_size + 1 to 2 × block_size, and so on. A block is a (contig, (position - 1) //
       block_size) pair. The blocks with marker sites are put in a random order.
    2. The marker sites of the blocks are taken block by block, in that order, until
       ``n_sites`` sites are taken. The last block gives only its first sites (by position),
       so exactly ``n_sites`` sites are drawn.

    With a single contig, this draws the same sites as the prototype script with the same
    seed.

    Parameters
    ----------
    marker_sites : pandas.DataFrame
        Marker sites, with columns ``contig`` and ``position`` (1-based). A site may be given
        more than once (e.g., once per alt allele).
    n_sites : int
        Number of sites to draw. 0, or at least the number of marker sites, takes every site.
    block_size : int
        Size of the blocks, in bp. Defaults to 5000, the largest span of the chunks of
        :func:`cleansweep.reads.filtered_base_counts`.
    random_state : int, optional
        Seed of the random order of the blocks.

    Returns
    -------
    pandas.DataFrame
        The sites drawn, each once, with columns ``contig`` and ``position``, sorted by
        contig (in order of first appearance in ``marker_sites``) and position.
    """
    contig_names = pd.unique(marker_sites["contig"].astype(str))
    contig_codes = pd.Categorical(marker_sites["contig"].astype(str),
                                  categories=contig_names).codes.astype(np.int64)
    positions = marker_sites["position"].to_numpy(dtype=np.int64)

    # Each site once, sorted by contig and position
    sites = np.unique(np.stack([contig_codes, positions], axis=1), axis=0) \
        if len(positions) else np.zeros((0, 2), dtype=np.int64)
    site_contigs, site_positions = sites[:, 0], sites[:, 1]

    if 0 < n_sites < len(site_positions):
        # 1. The block of each site, and a random rank for each block with sites
        blocks, block_of_site = np.unique(
            np.stack([site_contigs, (site_positions - 1) // block_size], axis=1),
            axis=0, return_inverse=True)
        block_of_site = block_of_site.ravel()
        block_rank = np.empty(len(blocks), dtype=np.int64)
        block_rank[np.random.default_rng(random_state).permutation(len(blocks))] = \
            np.arange(len(blocks))

        # 2. The sites sorted by the rank of their block, then by position, and the first
        # n_sites, sorted again by contig and position
        order = np.lexsort((site_positions, block_rank[block_of_site]))[:n_sites]
        order = order[np.lexsort((site_positions[order], site_contigs[order]))]
        site_contigs, site_positions = site_contigs[order], site_positions[order]

    return pd.DataFrame({"contig": contig_names[site_contigs] if len(site_contigs)
                         else np.zeros(0, dtype=object),
                         "position": site_positions})
