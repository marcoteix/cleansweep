"""
Reading the reads of the BAM file with the estimator's read rules.

Every part of CleanSweep that counts reads at a position uses the same rules, so that depths
measured in different places are on the same scale:

1. **Alignments.** Unmapped (0x4), secondary (0x100), QC-fail (0x200), duplicate (0x400) and
   supplementary (0x800) alignments are skipped, as are alignments without bases or base
   qualities. An alignment whose bases cannot be placed on the reference (no MD tag, no aligned
   bases, or an MD tag that does not match its CIGAR) gives no bases.
2. **Reads.** A read is a read pair: the two mates share a read name and are treated as one
   read. Where the mates overlap, each position keeps the base of the first alignment (in the
   order of the BAM file) that has one there.
3. **The window.** At a position p, a read's bases are its aligned bases within
   [p - window // 2, p + window // 2]. At p itself, bases of quality below
   ``min_base_quality`` are dropped first, so p keeps the read's first good-quality base.
   Only reads with a base at p are used.
4. **Read filters.** A read is left out if one of its alignments that gives it bases in the
   window has a mapping quality below ``min_mapping_quality``, or if those alignments have more
   than ``max_soft_clipped`` soft-clipped bases in total.

:func:`get_window_alignments` and :func:`filter_reads` apply these rules at one position and
return every base of every read in the window (the input of the linkage model).
:func:`filtered_base_counts` counts, at many positions, the reads with each base at the
position, with exactly the same result but much faster (see
:func:`chunk_filtered_base_counts`).

Coordinates are 1-based unless a docstring says otherwise.
"""

from dataclasses import dataclass
import re
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from cleansweep.typing import File

#: Alignments skipped everywhere: unmapped, secondary, QC-fail, duplicate and supplementary.
SKIP_FLAGS = 0x4 | 0x100 | 0x200 | 0x400 | 0x800

#: Tokens of an MD tag: a number of aligned positions where the read matches the reference, a
#: deletion from the read ("^" followed by the deleted reference bases), or a mismatch (the
#: reference base).
MD_TOKENS = re.compile(r"(\d+)|\^([A-Za-z]+)|([A-Za-z])")

#: Columns of the read counts: reads with an A, C, G or T, and with any other base.
COUNT_COLUMNS = ["A", "C", "G", "T", "other"]


@dataclass(frozen=True)
class ReadFilters:
    """
    The read rules shared by everything that counts reads (see the module docstring).

    Parameters
    ----------
    window : int
        Full width of the window around a position, in bp: bases within window // 2 of the
        position are used. Defaults to 1000.
    min_base_quality : int
        Minimum base quality (Phred) of a read's base at the position. Defaults to 13.
    min_mapping_quality : int
        Reads with an alignment of lower mapping quality in the window are left out. Defaults
        to 1, which leaves out reads with an alignment that maps equally well elsewhere.
    max_soft_clipped : int or None
        Reads with more soft-clipped bases than this, summed over their alignments in the
        window, are left out. None turns the check off. Defaults to 0.
    """

    window: int = 1000
    min_base_quality: int = 13
    min_mapping_quality: int = 1
    max_soft_clipped: Optional[int] = 0

    @property
    def half_window(self) -> int:
        """Bases within this distance of a position are in its window (window // 2)."""
        return self.window // 2


# ------------------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------------------

def md_aligned_length(md: str) -> int:
    """
    Number of aligned positions (alignment matches or mismatches) described by an MD tag.

    It is the sum of the numbers of matching positions, plus one per mismatch. Deleted bases
    ("^" followed by letters) are not aligned positions. An MD tag matches its alignment's
    CIGAR when this equals the number of aligned bases in the CIGAR (operations M, = and X).

    Parameters
    ----------
    md : str
        Value of the MD tag, e.g. "65T84" (150 aligned positions, one mismatch).

    Returns
    -------
    int
        Number of aligned positions.
    """
    n_aligned = 0
    for matches, deletion, mismatch in MD_TOKENS.findall(md):
        if matches:
            n_aligned += int(matches)
        elif mismatch:
            n_aligned += 1
    return n_aligned


def concatenated_ranges(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """
    The integer ranges starts[i], ..., starts[i] + lengths[i] - 1, one after the other,
    computed without a Python loop. For example, starts [5, 0] and lengths [2, 3] give
    [5, 6, 0, 1, 2].

    Parameters
    ----------
    starts : numpy.ndarray
        First value of each range.
    lengths : numpy.ndarray
        Number of values of each range (0 for an empty range).

    Returns
    -------
    numpy.ndarray
        Array of int64 with lengths.sum() values.
    """
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    # Index in the output of each range's first value
    output_starts = np.cumsum(lengths) - lengths
    return np.repeat(starts - output_starts, lengths) + np.arange(lengths.sum())


def interval_difference(
    start: int,
    end: int,
    covered: Sequence[Tuple[int, int]],
) -> list:
    """
    The parts of the interval of integers from start to end (both included) that are outside
    every interval in covered.

    Parameters
    ----------
    start : int
        First integer of the interval.
    end : int
        Last integer of the interval.
    covered : sequence of (int, int)
        Intervals (first, last), both included, in any order. They may overlap.

    Returns
    -------
    list of (int, int)
        The parts (first, last), from left to right. Empty if covered covers the whole
        interval.
    """
    parts = [(start, end)]
    for covered_start, covered_end in covered:
        remaining = []
        for part_start, part_end in parts:
            if covered_end < part_start or covered_start > part_end:
                # No overlap: the part is kept whole
                remaining.append((part_start, part_end))
                continue
            if part_start < covered_start:
                remaining.append((part_start, covered_start - 1))
            if part_end > covered_end:
                remaining.append((covered_end + 1, part_end))
        parts = remaining
    return parts


# ------------------------------------------------------------------------------------------
# One position: every base of every read in the window
# ------------------------------------------------------------------------------------------

def aligned_bases(read) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Bases of an alignment at its aligned positions, with the reference bases there.

    Aligned positions are those of CIGAR operations M, = and X; insertions, deletions and
    clipped bases are skipped. The reference bases come from the MD tag: a number counts
    positions where the read matches the reference, a letter is the reference base at a
    mismatch, and "^" followed by letters is a deletion from the read (which has no aligned
    read base). Elsewhere, the reference base is the read's base.

    Parameters
    ----------
    read : pysam.AlignedSegment
        The alignment.

    Returns
    -------
    tuple of numpy.ndarray or None
        One value per aligned position: 1-based reference positions, read bases and reference
        bases (ASCII codes), and base qualities (Phred). None if the alignment has no MD tag,
        no aligned bases, or an MD tag that does not match its CIGAR.
    """
    if not read.has_tag("MD"):
        return None

    # Positions of the aligned bases in the read and on the reference, from the CIGAR
    query_blocks, reference_blocks = [], []
    query_pos, reference_pos = 0, read.reference_start
    for operation, length in read.cigartuples:
        if operation in (0, 7, 8):    # M, =, X: aligned bases
            query_blocks.append(np.arange(query_pos, query_pos + length))
            reference_blocks.append(np.arange(reference_pos, reference_pos + length))
            query_pos += length
            reference_pos += length
        elif operation in (1, 4):     # I, S: bases in the read only
            query_pos += length
        elif operation in (2, 3):     # D, N: positions in the reference only
            reference_pos += length
        # H, P: neither

    if not query_blocks:
        return None
    query_positions = np.concatenate(query_blocks)
    reference_positions = np.concatenate(reference_blocks) + 1

    bases = np.frombuffer(read.query_sequence.encode("ascii"), dtype=np.uint8)[query_positions]
    phred = np.asarray(read.query_qualities, dtype=np.int16)[query_positions]

    # Reference bases: the read's bases, except at the mismatches listed in the MD tag
    ref_bases = bases.copy()
    n_aligned = 0
    for matches, deletion, mismatch in MD_TOKENS.findall(read.get_tag("MD")):
        if matches:
            n_aligned += int(matches)
        elif mismatch:
            if n_aligned >= len(ref_bases):
                return None
            ref_bases[n_aligned] = ord(mismatch.upper())
            n_aligned += 1
        # A deletion has no aligned read base

    if n_aligned != len(ref_bases):
        return None

    return reference_positions, bases, ref_bases, phred


def get_window_alignments(
    bam_path: File,
    contig: str,
    position: int,
    window: int = 1000,
    min_base_quality: int = 13,
) -> pd.DataFrame:
    """
    Every aligned base within the window of every read with a good-quality base at a
    position (rules 1–3 of the module docstring).

    The reference base at each position comes from the MD tag (see :func:`aligned_bases`),
    so no FASTA file is needed.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    contig : str
        Contig of the position.
    position : int
        1-based position.
    window : int
        Full width of the window, in bp: bases within window // 2 of the position are
        collected. Defaults to 1000.
    min_base_quality : int
        Minimum base quality (Phred) at the position. Defaults to 13.

    Returns
    -------
    pandas.DataFrame
        Indexed by (read, position), with columns:

        - ``base``: the read's base (one-letter string);
        - ``ref_base``: the reference base (from the MD tag);
        - ``quality``: probability of a sequencing error, 10^(-Q/10);
        - ``alignment``: which alignment of the read the base comes from (0 for the first in
          the BAM file);
        - ``mapping_quality`` and ``soft_clipped``: of that alignment.

        Empty if no read has a good-quality base at the position.
    """
    from pysam import AlignmentFile

    window_start = position - window // 2
    window_end = position + window // 2

    # --- Pass 1: group the alignments overlapping the window by read name ---
    alignments_by_read = {}
    with AlignmentFile(str(bam_path), mode="rb") as alignment_file:
        # fetch takes 0-based coordinates and rejects negative ones (near the contig start)
        for read in alignment_file.fetch(contig, max(window_start - 1, 0), window_end):
            if read.flag & SKIP_FLAGS:
                continue
            if read.query_sequence is None or read.query_qualities is None:
                continue
            alignments_by_read.setdefault(read.query_name, []).append(read)

    # --- Pass 2: collect the bases of reads with an alignment spanning the position ---
    # Each alignment gives numpy arrays (one value per aligned base in the window), which are
    # joined at the end. Python objects per base would take gigabytes at sites covered by tens
    # of thousands of reads
    read_names = []
    columns = {name: [] for name in ["read", "position", "base", "ref_base", "phred",
                                     "alignment", "mapping_quality", "soft_clipped"]}

    for read_name, alignments in alignments_by_read.items():

        # Skip reads with no alignment spanning the position (0-based position - 1)
        if not any(read.reference_start < position <= read.reference_end
                   for read in alignments):
            continue

        read_number = len(read_names)
        read_names.append(read_name)

        for alignment_index, read in enumerate(alignments):
            aligned = aligned_bases(read)
            if aligned is None:
                continue
            positions, bases, ref_bases, phred = aligned

            # Bases within the window. At the position itself, only bases of sufficient
            # quality are used
            keep = (positions >= window_start) & (positions <= window_end) \
                & ~((positions == position) & (phred < min_base_quality))
            n_kept = int(keep.sum())

            soft_clipped = sum(length for operation, length in read.cigartuples
                               if operation == 4)

            columns["read"].append(np.full(n_kept, read_number))
            columns["position"].append(positions[keep])
            columns["base"].append(bases[keep])
            columns["ref_base"].append(ref_bases[keep])
            columns["phred"].append(phred[keep])
            columns["alignment"].append(np.full(n_kept, alignment_index, dtype=np.int8))
            columns["mapping_quality"].append(
                np.full(n_kept, read.mapping_quality, dtype=np.int16))
            columns["soft_clipped"].append(np.full(n_kept, soft_clipped, dtype=np.int32))

    output_columns = ["base", "ref_base", "quality", "alignment", "mapping_quality",
                      "soft_clipped"]
    empty = pd.DataFrame(
        columns=output_columns,
        index=pd.MultiIndex.from_tuples([], names=["read", "position"]),
    )
    if not read_names:
        return empty

    columns = {name: np.concatenate(arrays) for name, arrays in columns.items()}
    if len(columns["read"]) == 0:
        return empty

    # Bases are stored as ASCII codes. Convert them to one-letter strings (Python keeps a
    # single copy of each one-letter string, so this takes little memory)
    letters = np.array([chr(code) for code in range(256)], dtype=object)

    df = pd.DataFrame({
        "base": letters[columns["base"]],
        "ref_base": letters[columns["ref_base"]],
        # Probability of a sequencing error from the Phred base quality
        "quality": 10 ** (columns["phred"] / -10),
        "alignment": columns["alignment"],
        "mapping_quality": columns["mapping_quality"],
        "soft_clipped": columns["soft_clipped"],
    }, index=pd.MultiIndex.from_arrays(
        [np.array(read_names, dtype=object)[columns["read"]], columns["position"]],
        names=["read", "position"],
    ))

    # Where the mates of a pair overlap, keep the base of the first alignment
    df = df[~df.index.duplicated(keep="first")]

    # Keep only reads with a base at the position
    positions = df.index.get_level_values("position")
    reads_at_position = df.index.get_level_values("read")[positions == position]
    df = df[df.index.get_level_values("read").isin(reads_at_position)]

    return df if not df.empty else empty


def filter_reads(
    pileups: pd.DataFrame,
    min_mapping_quality: int = 0,
    max_soft_clipped: Optional[int] = None,
) -> pd.DataFrame:
    """
    Leave out reads likely to be misplaced or to come from a genome with a different
    structure (rule 4 of the module docstring).

    Each read is judged on the alignments that give it rows in ``pileups``: an alignment whose
    bases were all taken by its mate does not count.

    Parameters
    ----------
    pileups : pandas.DataFrame
        Output of :func:`get_window_alignments`.
    min_mapping_quality : int
        Reads with an alignment of lower mapping quality are left out. Defaults to 0 (no read
        is left out).
    max_soft_clipped : int or None
        Reads with more soft-clipped bases than this, summed over their alignments, are left
        out. None turns the check off. Defaults to None.

    Returns
    -------
    pandas.DataFrame
        ``pileups`` without the rows of the reads left out.
    """
    if pileups.empty or (min_mapping_quality <= 0 and max_soft_clipped is None):
        return pileups

    by_read = pileups.groupby(level="read")

    # Lowest mapping quality over the read's alignments
    keep = by_read.mapping_quality.min() >= min_mapping_quality

    # Soft-clipped bases, summed over the read's alignments (each alignment counted once)
    if max_soft_clipped is not None:
        soft_clipped = pileups.groupby([pileups.index.get_level_values("read"),
                                        pileups.alignment]).soft_clipped.first() \
            .groupby(level=0).sum()
        keep &= soft_clipped.reindex(keep.index) <= max_soft_clipped

    return pileups[keep.reindex(pileups.index.get_level_values("read")).to_numpy()]


def window_reads(
    bam_path: File,
    contig: str,
    position: int,
    filters: ReadFilters,
) -> pd.DataFrame:
    """
    The reads the estimator uses at a position: :func:`get_window_alignments` followed by
    :func:`filter_reads`.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    contig : str
        Contig of the position.
    position : int
        1-based position.
    filters : ReadFilters
        The read rules.

    Returns
    -------
    pandas.DataFrame
        See :func:`get_window_alignments`.
    """
    pileups = get_window_alignments(bam_path, contig, position, window=filters.window,
                                    min_base_quality=filters.min_base_quality)
    return filter_reads(pileups, min_mapping_quality=filters.min_mapping_quality,
                        max_soft_clipped=filters.max_soft_clipped)


def mean_mapping_quality(bam_path: File, contig: str, position: int) -> float:
    """
    Mean mapping quality of the alignments covering a position.

    The skipped alignments are those of rule 1 (unmapped, secondary, supplementary, duplicate
    and QC-fail). There is no base-quality filter.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    contig : str
        Contig of the position.
    position : int
        1-based position.

    Returns
    -------
    float
        Mean mapping quality; NaN if no alignment covers the position.
    """
    from pysam import AlignmentFile

    with AlignmentFile(str(bam_path), mode="rb") as alignment_file:
        # fetch takes 0-based, half-open coordinates: [position - 1, position) is the
        # 1-based position
        mapping_qualities = [
            read.mapping_quality
            for read in alignment_file.fetch(contig, position - 1, position)
            if not read.flag & SKIP_FLAGS
        ]

    return float(np.mean(mapping_qualities)) if mapping_qualities else np.nan


# ------------------------------------------------------------------------------------------
# Many positions: read counts, vectorized
# ------------------------------------------------------------------------------------------

def read_chunk_alignments(bam_path: File, contig: str, start: int, end: int) -> dict:
    """
    Read the alignments overlapping a region once, keeping only what counting reads at its
    positions needs (see :func:`chunk_filtered_base_counts`).

    Alignments are skipped as in :func:`get_window_alignments`. So are the alignments whose
    bases cannot be placed on the reference (for which :func:`aligned_bases` returns None):
    those without an MD tag, without aligned bases, or with an MD tag that does not match the
    CIGAR. They give the estimator no bases, so leaving them out does not change the counts.

    The aligned positions of an alignment are stored as blocks: one block per CIGAR operation
    M, = or X, made of consecutive reference positions and consecutive read bases. Insertions
    (I) and soft clips (S) move to later read bases, deletions (D) and skipped regions (N) to
    later reference positions, and hard clips (H) and padding (P) move neither.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    contig : str
        Contig of the region.
    start : int
        0-based start of the region (as in pysam's fetch). Negative values are set to 0.
    end : int
        0-based end of the region (excluded).

    Returns
    -------
    dict of numpy.ndarray
        Alignments are numbered from 0 in the order of the BAM file, and reads (read pairs)
        from 0 in the order they first appear:

        - ``alignment_read``: read of each alignment;
        - ``mapping_quality``: mapping quality of each alignment;
        - ``soft_clipped``: number of soft-clipped bases of each alignment;
        - ``sequence_start``: index of each alignment's first read base in ``bases`` and
          ``qualities``;
        - ``bases``: read bases (ASCII codes) of every alignment, one after the other;
        - ``qualities``: base qualities (Phred) of every alignment, in the same order;
        - ``block_alignment``: alignment of each block. Blocks are sorted by alignment, then
          by position;
        - ``block_start``, ``block_end``: first and last 1-based reference positions of each
          block;
        - ``block_read_start``: index of the block's first base among its alignment's bases.
    """
    from pysam import AlignmentFile

    read_numbers = {}
    alignment_read, mapping_quality, soft_clipped, sequences, qualities = [], [], [], [], []
    block_alignment, block_start, block_end, block_read_start = [], [], [], []

    with AlignmentFile(str(bam_path), mode="rb") as alignment_file:
        # fetch takes 0-based coordinates and rejects negative ones (near the contig start)
        for read in alignment_file.fetch(contig, max(start, 0), end):
            if read.flag & SKIP_FLAGS:
                continue
            sequence, quality = read.query_sequence, read.query_qualities
            if sequence is None or quality is None or not read.has_tag("MD"):
                continue

            # Aligned blocks (first and last 1-based reference positions, index of the first
            # read base), number of aligned bases and soft-clipped bases, from the CIGAR
            cigar = read.cigartuples
            reference_pos = read.reference_start + 1
            if len(cigar) == 1 and cigar[0][0] in (0, 7, 8):
                # Most alignments: every base aligned (e.g., 150M), in a single block
                n_aligned = cigar[0][1]
                blocks = [(reference_pos, reference_pos + n_aligned - 1, 0)]
                n_soft_clipped = 0
            else:
                blocks = []
                read_pos, n_aligned, n_soft_clipped = 0, 0, 0
                for operation, length in cigar:
                    if operation in (0, 7, 8):    # M, =, X: aligned bases
                        blocks.append((reference_pos, reference_pos + length - 1, read_pos))
                        read_pos += length
                        reference_pos += length
                        n_aligned += length
                    elif operation == 1:          # I: bases in the read only
                        read_pos += length
                    elif operation == 4:          # S: soft-clipped bases, in the read only
                        read_pos += length
                        n_soft_clipped += length
                    elif operation in (2, 3):     # D, N: positions in the reference only
                        reference_pos += length
                    # H, P: neither

            # Skip the alignments whose bases aligned_bases cannot place on the reference
            if n_aligned == 0 or md_aligned_length(read.get_tag("MD")) != n_aligned:
                continue

            alignment_number = len(alignment_read)
            alignment_read.append(read_numbers.setdefault(read.query_name, len(read_numbers)))
            mapping_quality.append(read.mapping_quality)
            soft_clipped.append(n_soft_clipped)
            sequences.append(sequence)
            qualities.append(quality)
            for first, last, read_start in blocks:
                block_alignment.append(alignment_number)
                block_start.append(first)
                block_end.append(last)
                block_read_start.append(read_start)

    lengths = np.array([len(sequence) for sequence in sequences], dtype=np.int64)
    return {
        "alignment_read": np.array(alignment_read, dtype=np.int64),
        "mapping_quality": np.array(mapping_quality, dtype=np.int64),
        "soft_clipped": np.array(soft_clipped, dtype=np.int64),
        "sequence_start": np.cumsum(lengths) - lengths,
        "bases": np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8),
        # query_qualities are arrays of unsigned bytes, which join like bytes
        "qualities": np.frombuffer(b"".join(qualities), dtype=np.uint8),
        "block_alignment": np.array(block_alignment, dtype=np.int64),
        "block_start": np.array(block_start, dtype=np.int64),
        "block_end": np.array(block_end, dtype=np.int64),
        "block_read_start": np.array(block_read_start, dtype=np.int64),
    }


def alignment_rows(alignments: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The rows of each alignment: its aligned positions that no earlier alignment of the same
    read (in the order of the BAM file) has, as intervals. Where the mates of a read pair
    overlap, the positions they share are rows of the first mate only.

    Most reads have one or two alignments of a single block each, and their rows are computed
    all at once with numpy: the first alignment's rows are its block, and the second's are the
    parts of its block before and after the first alignment's block. The rows of the other
    reads (with an insertion or a deletion, or with more than two alignments; about 1–2% of
    reads) are computed one alignment at a time with :func:`interval_difference`.

    Parameters
    ----------
    alignments : dict
        Output of :func:`read_chunk_alignments`.

    Returns
    -------
    tuple of numpy.ndarray
        (row_alignment, row_start, row_end), one value per interval of rows, sorted by
        alignment: the alignment, and the first and last 1-based positions of the interval
        (both included).
    """
    alignment_read = alignments["alignment_read"]
    block_alignment = alignments["block_alignment"]
    block_start, block_end = alignments["block_start"], alignments["block_end"]
    n_alignments = len(alignment_read)
    n_reads = int(alignment_read.max()) + 1 if n_alignments else 0

    # The blocks of alignment a are block_first[a] to block_first[a + 1] - 1
    block_first = np.searchsorted(block_alignment, np.arange(n_alignments + 1))
    n_blocks = np.diff(block_first)

    # The alignments of read r, in the order of the BAM file, are
    # read_alignments[read_first[r]:read_first[r + 1]]
    read_alignments = np.argsort(alignment_read, kind="stable")
    read_first = np.searchsorted(alignment_read[read_alignments], np.arange(n_reads + 1))
    n_read_alignments = np.diff(read_first)

    # Simple reads: one or two alignments, each with a single block
    most_blocks = np.maximum.reduceat(n_blocks[read_alignments], read_first[:-1]) \
        if n_reads else np.zeros(0, dtype=np.int64)
    is_simple = (n_read_alignments <= 2) & (most_blocks == 1)

    # Rows of the simple reads: (alignment, first position, last position) arrays
    row_parts = []
    simple_reads = np.flatnonzero(is_simple)
    first_alignment = read_alignments[read_first[simple_reads]]
    first_block = block_first[first_alignment]
    row_parts.append((first_alignment, block_start[first_block], block_end[first_block]))

    two_alignments = simple_reads[n_read_alignments[simple_reads] == 2]
    earlier = block_first[read_alignments[read_first[two_alignments]]]
    second_alignment = read_alignments[read_first[two_alignments] + 1]
    second = block_first[second_alignment]
    # The part of the second block before the first block, and the part after it
    row_parts.append((second_alignment, block_start[second],
                      np.minimum(block_end[second], block_start[earlier] - 1)))
    row_parts.append((second_alignment, np.maximum(block_start[second], block_end[earlier] + 1),
                      block_end[second]))

    # Rows of the other reads, one alignment at a time: each block, minus the blocks of the
    # read's earlier alignments
    other_rows = []
    starts, ends = block_start.tolist(), block_end.tolist()
    for read in np.flatnonzero(~is_simple):
        earlier_blocks = []
        for alignment in read_alignments[read_first[read]:read_first[read + 1]]:
            blocks = range(block_first[alignment], block_first[alignment + 1])
            for block in blocks:
                for first, last in interval_difference(starts[block], ends[block],
                                                       earlier_blocks):
                    other_rows.append((alignment, first, last))
            earlier_blocks.extend((starts[block], ends[block]) for block in blocks)
    if other_rows:
        row_parts.append(tuple(np.array(column, dtype=np.int64)
                               for column in zip(*other_rows)))

    # Join the parts, leave out the empty intervals and sort by alignment
    row_alignment, row_start, row_end = (np.concatenate(column) for column in zip(*row_parts))
    not_empty = row_start <= row_end
    row_alignment, row_start, row_end = \
        row_alignment[not_empty], row_start[not_empty], row_end[not_empty]
    order = np.argsort(row_alignment, kind="stable")
    return row_alignment[order], row_start[order], row_end[order]


def chunk_filtered_base_counts(
    bam_path: File,
    contig: str,
    positions: np.ndarray,
    filters: ReadFilters,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Number of reads with each base among the reads the estimator would use at each of a set
    of nearby positions.

    The reads are counted with the rules of the module docstring, exactly as
    :func:`get_window_alignments` followed by :func:`filter_reads` would select them, and each
    read is counted under its base at the position.

    Applying these rules position by position would read and process the same alignments
    again at every nearby position, so instead:

    - The alignments around all the positions are read from the BAM file once, keeping a few
      values per alignment (:func:`read_chunk_alignments`).
    - The rows of each alignment are computed once, as intervals: its aligned positions that
      no earlier alignment of the read has (:func:`alignment_rows`). An alignment gives a read
      rows in the window of a position if it has a row there other than at the position
      itself, or if it gives the read's base at the position (the base at the position is
      the first good-quality one, so a low-quality base there gives no row).
    - The positions are then counted together with numpy, ``batch_size`` positions at a time
      (which bounds the memory used), without a Python loop over positions or reads.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    contig : str
        Contig of the positions.
    positions : numpy.ndarray
        Sorted 1-based positions.
    filters : ReadFilters
        The read rules.
    batch_size : int
        Number of positions counted together. Larger batches use more memory. Defaults to 256.

    Returns
    -------
    numpy.ndarray
        One row per position, in the order of positions, and five columns: the number of
        reads used there with an A, a C, a G, a T, and any other base.
    """
    half_window = filters.half_window
    min_base_quality = filters.min_base_quality
    min_mapping_quality = filters.min_mapping_quality
    max_soft_clipped = filters.max_soft_clipped

    positions = np.asarray(positions, dtype=np.int64)
    counts = np.zeros((len(positions), 5), dtype=int)
    if len(positions) == 0:
        return counts

    # Column of each base (by ASCII code) in the output: A, C, G, T, then any other base
    column_of_base = np.full(256, 4, dtype=np.int64)
    for column, base in enumerate("ACGT"):
        column_of_base[ord(base)] = column_of_base[ord(base.lower())] = column

    # --- The alignments overlapping the window of some position ---
    alignments = read_chunk_alignments(
        bam_path, contig, int(positions[0]) - half_window - 1, int(positions[-1]) + half_window)
    alignment_read = alignments["alignment_read"]
    if len(alignment_read) == 0:
        return counts
    n_reads = int(alignment_read.max()) + 1
    block_alignment = alignments["block_alignment"]
    block_start = alignments["block_start"]

    # --- The rows of each alignment. The rows of alignment a are row_first[a] to
    # row_first[a + 1] - 1 ---
    row_alignment, row_start, row_end = alignment_rows(alignments)
    row_first = np.searchsorted(row_alignment, np.arange(len(alignment_read) + 1))

    # The alignments of read r, in the order of the BAM file, are
    # read_alignments[read_first[r]:read_first[r + 1]]
    read_alignments = np.argsort(alignment_read, kind="stable")
    read_first = np.searchsorted(alignment_read[read_alignments], np.arange(n_reads + 1))

    for batch_start in range(0, len(positions), batch_size):
        batch = positions[batch_start:batch_start + batch_size]

        # --- Every aligned base at the positions of the batch. A block covers the positions
        # batch[first[b]] to batch[first[b] + n_covered[b] - 1] ---
        first = np.searchsorted(batch, block_start, side="left")
        n_covered = np.searchsorted(batch, alignments["block_end"], side="right") - first
        base_block = np.repeat(np.arange(len(block_alignment)), n_covered)
        base_position = concatenated_ranges(first, n_covered)   # index in batch
        base_alignment = block_alignment[base_block]
        # Index of each base in alignments["bases"] and alignments["qualities"]
        base_index = alignments["sequence_start"][base_alignment] \
            + alignments["block_read_start"][base_block] \
            + batch[base_position] - block_start[base_block]

        # Bases of a quality below min_base_quality are dropped
        is_good = alignments["qualities"][base_index] >= min_base_quality
        base_position = base_position[is_good]
        base_alignment = base_alignment[is_good]
        base_index = base_index[is_good]
        if len(base_index) == 0:
            continue

        # --- The base of each read at each position: its first good base, from the
        # alignment with the smallest number. The bases are in the order of their alignments,
        # and np.unique gives the first occurrence of each (position, read) pair ---
        base_read = alignment_read[base_alignment]
        _, first_base = np.unique(base_position * n_reads + base_read, return_index=True)
        pair_position = base_position[first_base]
        pair_read = base_read[first_base]
        pair_base_alignment = base_alignment[first_base]
        pair_column = column_of_base[alignments["bases"][base_index[first_base]]]

        # --- Every alignment of the read of each (position, read) pair ---
        n_pair_alignments = read_first[pair_read + 1] - read_first[pair_read]
        pair_of = np.repeat(np.arange(len(pair_read)), n_pair_alignments)
        alignment = read_alignments[concatenated_ranges(read_first[pair_read],
                                                        n_pair_alignments)]
        position = batch[pair_position][pair_of]
        window_start = np.maximum(position - half_window, 1)
        window_end = position + half_window

        # Whether each alignment gives the read rows in the window: the number of its rows in
        # the window other than at the position itself, summed over its intervals of rows
        n_intervals = row_first[alignment + 1] - row_first[alignment]
        interval_of = np.repeat(np.arange(len(alignment)), n_intervals)
        interval = concatenated_ranges(row_first[alignment], n_intervals)
        n_in_window = np.clip(
            np.minimum(row_end[interval], window_end[interval_of])
            - np.maximum(row_start[interval], window_start[interval_of]) + 1, 0, None)
        has_position = (row_start[interval] <= position[interval_of]) \
            & (position[interval_of] <= row_end[interval])
        other_rows = np.bincount(interval_of, weights=n_in_window - has_position,
                                 minlength=len(alignment))
        gives_rows = (other_rows > 0) | (alignment == pair_base_alignment[pair_of])

        # --- filter_reads, over the alignments that give rows. Every pair has at least one
        # such alignment: the one that gives its base ---
        pair_first = np.cumsum(n_pair_alignments) - n_pair_alignments
        lowest_mapping_quality = np.minimum.reduceat(
            np.where(gives_rows, alignments["mapping_quality"][alignment],
                     np.iinfo(np.int64).max), pair_first)
        is_kept = lowest_mapping_quality >= min_mapping_quality
        if max_soft_clipped is not None:
            total_soft_clipped = np.add.reduceat(
                np.where(gives_rows, alignments["soft_clipped"][alignment], 0), pair_first)
            is_kept &= total_soft_clipped <= max_soft_clipped

        counts[batch_start:batch_start + len(batch)] = np.bincount(
            pair_position[is_kept] * 5 + pair_column[is_kept], minlength=5 * len(batch)
        ).reshape(-1, 5)

    return counts


def split_into_chunks(positions: np.ndarray, max_chunk_span: int) -> list:
    """
    Split sorted positions into chunks of nearby positions.

    A new chunk starts where a position is more than ``max_chunk_span`` bp after the first
    position of the current chunk.

    Parameters
    ----------
    positions : numpy.ndarray
        Sorted positions.
    max_chunk_span : int
        Largest distance between the first and last positions of a chunk.

    Returns
    -------
    list of numpy.ndarray
        The chunks, in order.
    """
    if len(positions) == 0:
        return []
    chunk_starts = [0]
    for index in range(1, len(positions)):
        if positions[index] - positions[chunk_starts[-1]] > max_chunk_span:
            chunk_starts.append(index)
    return np.split(positions, chunk_starts[1:])


def filtered_base_counts(
    bam_path: File,
    sites: pd.DataFrame,
    filters: ReadFilters,
    threads: int = 1,
    max_chunk_span: int = 5000,
    batch_size: int = 256,
) -> pd.DataFrame:
    """
    Number of reads with each base among the reads the estimator would use at each site (the
    filtered depth).

    These are the reads (read pairs) with a base of quality at least ``min_base_quality`` at
    the site whose alignments within the window pass the read filters, with overlapping mates
    counted once: the reads that the estimator would use if the site were a candidate with
    nearby markers.

    The positions of each contig are sorted and split into chunks of nearby positions
    (spanning at most ``max_chunk_span`` bp; chunks never span contigs). The reads of each
    chunk are read once and all its positions are counted together (see
    :func:`chunk_filtered_base_counts`). Up to ``threads`` chunks are counted at the same time,
    each in its own worker process: the counting runs Python and numpy code that holds the
    global interpreter lock, so threads would mostly run one at a time.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    sites : pandas.DataFrame
        Sites to count, with columns ``contig`` and ``position`` (1-based). Each site must be
        given once.
    filters : ReadFilters
        The read rules.
    threads : int
        Number of worker processes. Defaults to 1 (no worker process).
    max_chunk_span : int
        Largest span of a chunk, in bp. Larger chunks use more memory. Defaults to 5000.
    batch_size : int
        Positions counted together within a chunk (see :func:`chunk_filtered_base_counts`).
        Defaults to 256.

    Returns
    -------
    pandas.DataFrame
        One row per site, in the order of ``sites``, indexed by (contig, position), with the
        number of reads with each base in columns A, C, G and T, and with any other base in
        column ``other``.

    Raises
    ------
    ValueError
        If a site is given more than once.
    """
    from joblib import Parallel, delayed

    contigs = sites["contig"].astype(str).to_numpy()
    positions = sites["position"].to_numpy(dtype=np.int64)
    index = pd.MultiIndex.from_arrays([contigs, positions], names=["contig", "position"])
    if index.has_duplicates:
        raise ValueError("Each site must be given once.")

    # Chunks of sorted positions, per contig, and where their counts go in the output
    tasks, destinations = [], []
    for contig in pd.unique(contigs):
        rows = np.flatnonzero(contigs == contig)
        order = rows[np.argsort(positions[rows], kind="stable")]
        sorted_positions = positions[order]
        offset = 0
        for chunk in split_into_chunks(sorted_positions, max_chunk_span):
            tasks.append(delayed(chunk_filtered_base_counts)(
                bam_path, contig, chunk, filters, batch_size))
            destinations.append(order[offset:offset + len(chunk)])
            offset += len(chunk)

    counts = np.zeros((len(sites), 5), dtype=int)
    if tasks:
        for destination, chunk_counts in zip(destinations, Parallel(n_jobs=threads)(tasks)):
            counts[destination] = chunk_counts

    return pd.DataFrame(counts, index=index, columns=COUNT_COLUMNS)


# ------------------------------------------------------------------------------------------
# BAM checks
# ------------------------------------------------------------------------------------------

def check_bam(bam_path: File, contigs: dict, n_alignments: int = 1000) -> None:
    """
    Check that a BAM file can be used: it is indexed, has the target's contigs with the right
    lengths, and its alignments have MD tags.

    Parameters
    ----------
    bam_path : str or Path
        BAM file.
    contigs : dict of str to int
        Target contig names and lengths.
    n_alignments : int
        Number of alignments checked for MD tags (the first ones of the target's contigs).
        Defaults to 1000.

    Raises
    ------
    FileNotFoundError
        If the BAM file does not exist.
    ValueError
        If the BAM file has no index, lacks a target contig, has a contig of another length,
        or if none of the checked alignments has an MD tag.
    """
    from pathlib import Path
    from pysam import AlignmentFile

    if not Path(bam_path).exists():
        raise FileNotFoundError(f"BAM file {bam_path} does not exist.")

    with AlignmentFile(str(bam_path), mode="rb") as alignment_file:
        if not alignment_file.has_index():
            raise ValueError(f"BAM file {bam_path} has no index. Index it with "
                             "`samtools index`.")
        lengths = dict(zip(alignment_file.references, alignment_file.lengths))
        for contig, length in contigs.items():
            if contig not in lengths:
                raise ValueError(f"The target contig {contig} is not in the BAM file "
                                 f"{bam_path}. Were the reads aligned to the reference of "
                                 "cleansweep prepare?")
            if lengths[contig] != length:
                raise ValueError(f"The target contig {contig} is {length} bp long in the "
                                 f"prepare file, but {lengths[contig]} bp in {bam_path}.")

        n_checked, n_with_md = 0, 0
        for contig in contigs:
            for read in alignment_file.fetch(contig):
                if read.flag & SKIP_FLAGS:
                    continue
                n_checked += 1
                n_with_md += read.has_tag("MD")
                if n_checked >= n_alignments:
                    break
            if n_checked >= n_alignments:
                break

    if n_checked and not n_with_md:
        raise ValueError(f"The alignments of {bam_path} have no MD tags, which CleanSweep "
                         "needs to know the reference base under each read base. bwa mem "
                         "writes them; otherwise add them with `samtools calmd -b <bam> "
                         "<reference.fa> > <out.bam>` and index the result.")


def bam_sample_name(bam_path: File) -> Optional[str]:
    """
    Sample name of a BAM file: the SM of its first read group, if it has one.

    Parameters
    ----------
    bam_path : str or Path
        BAM file.

    Returns
    -------
    str or None
        The sample name, or None if the BAM file has no read group with an SM tag.
    """
    from pysam import AlignmentFile

    with AlignmentFile(str(bam_path), mode="rb") as alignment_file:
        for read_group in alignment_file.header.to_dict().get("RG", []):
            if read_group.get("SM"):
                return str(read_group["SM"])
    return None
