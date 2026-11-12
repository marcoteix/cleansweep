"""
``cleansweep prepare``: build the alignment reference and find the markers and gaps.

The plate sweep's reads are aligned to one reference that holds the target strain's genome and
the background strains' genomes, with the parts of the background genomes that align to the
target cut out. Reads from regions that the target shares with a background strain therefore
map to the target's contigs, and reads from regions specific to a background strain map to that
background's contigs.

For each background FASTA, :class:`NucmerAlignment` aligns it to the target with nucmer, and:

- cuts the regions of each background contig that align to the target (identity at least
  ``min_identity`` and length at least ``min_length``) out of that contig, and appends what is
  left to the alignment reference (``cleansweep.reference.fa``);
- records the markers (``show-snps``): the positions where the target reference and the
  background reference differ, within any alignment.

The gaps are the regions of the target that no background aligns to (with the same identity
and length thresholds). Only target reads should map there, so they give the target's depth of
coverage.

The results are written to ``cleansweep.prepare.swp`` (version 2, see
:mod:`cleansweep.prepare_data`).
"""

from copy import deepcopy
from dataclasses import dataclass
import gzip
import logging
from pathlib import Path
import shutil
import subprocess
from typing import List, Optional, Sequence, Tuple, Union

from Bio import SeqIO
from Bio.Seq import Seq
import pandas as pd

from cleansweep.prepare_data import (
    BACKGROUND_COLUMNS, NUCMER_SNPS_HEADER, PrepareData, empty_markers, normalize_markers,
    save_prepare,
)
from cleansweep.typing import Directory, File

#: Columns of nucmer ``show-coords -l -q -T``.
NUCMER_COORDS_HEADER = [
    "ref_start", "ref_end", "query_start", "query_end", "ref_aln_len", "query_aln_len",
    "pct_identity", "ref_len", "query_len", "ref", "query",
]

#: File extensions removed from a background FASTA's name to name its strain.
FASTA_EXTENSIONS = (".fa", ".fasta", ".fna", ".ffn", ".fas", ".fsa")

Interval = Tuple[int, int]


@dataclass
class NucmerAlignment:
    """
    Build the alignment reference, and find the markers and gaps, with nucmer.

    Parameters
    ----------
    min_identity : float
        Background regions that align to the target with at least this identity (a fraction,
        0 to 1) are cut out of the background contigs, and are not gaps. Defaults to 0.95.
    min_length : int
        ... and with an alignment of at least this length (bp, the longer of the two aligned
        lengths). Defaults to 150; the insert size is a good value.
    """

    min_identity: float = 0.95
    min_length: int = 150

    def prepare(
        self,
        reference: File,
        queries: Optional[List[File]],
        output: Directory,
        tmp_dir: Union[None, Directory] = None,
        keep_tmp: bool = True,
    ) -> PrepareData:
        """
        Write ``cleansweep.reference.fa`` and ``cleansweep.prepare.swp`` to ``output``.

        Parameters
        ----------
        reference : str or Path
            FASTA of the target strain (may be gzipped).
        queries : list of str or Path, or None
            FASTAs of the background strains (may be gzipped), one per strain. None or an
            empty list prepares the target alone: no markers, and the whole target is a gap.
        output : str or Path
            Output directory (created if needed).
        tmp_dir : str or Path, optional
            Directory for nucmer's files and unzipped inputs. Defaults to ``output/tmp``.
        keep_tmp : bool
            Keep the temporary directory. Defaults to True.

        Returns
        -------
        PrepareData
            What was written to ``cleansweep.prepare.swp``.

        Raises
        ------
        ValueError
            If two sequences of the alignment reference would share a name, or the target
            FASTA is empty.
        RuntimeError
            If a nucmer command fails.
        """
        outdir = Path(output)
        outdir.mkdir(parents=True, exist_ok=True)
        tmp_dir = outdir.joinpath("tmp") if tmp_dir is None else Path(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        queries = list(queries) if queries else []
        strains = background_strain_names(queries)

        # nucmer needs uncompressed FASTAs
        reference, unzipped_queries = self._unzip_fastas(reference, queries, tmp_dir)

        # 1. The target's contigs start the alignment reference
        output_fasta = outdir.joinpath("cleansweep.reference.fa")
        with self.open_fasta(reference) as handle:
            target_records = list(SeqIO.parse(handle, "fasta"))
        if not target_records:
            raise ValueError(f"The target FASTA {reference} has no sequences.")
        contigs = {record.id: len(record.seq) for record in target_records}
        if len(contigs) != len(target_records):
            raise ValueError(f"The target FASTA {reference} has several sequences with the "
                             "same name.")
        with open(output_fasta, "w") as handle:
            SeqIO.write(target_records, handle, "fasta")
        reference_names = set(contigs)

        # 2. Each background: align, find the markers, and append its masked contigs
        markers, background_rows = [], []
        aligned_on_target = {contig: [] for contig in contigs}
        for n, (query, original, strain) in enumerate(zip(unzipped_queries, queries, strains)):
            logging.info(f"Aligning background {original} (strain {strain}) to the target...")
            delta_file = tmp_dir.joinpath(f"nucmer.{n}.delta")
            coords_file = tmp_dir.joinpath(f"nucmer.{n}.coords")
            self.nucmer(reference, query, delta_file)
            self.get_coords(delta_file, coords_file)
            coords = self.read_coords(coords_file)
            passing = self.passing_alignments(coords)

            snps = self.get_snps(delta_file)
            logging.info(f"Found {len(snps)} markers between the target and {strain}.")
            markers.append(pd.DataFrame({
                "contig": snps["ref_id"].astype(str),
                "position": snps["pos"],
                "ref": snps["ref"].astype(str),
                "alt": snps["alt"].astype(str),
                "background_contig": snps["query_id"].astype(str),
                "background_strain": strain,
                "background_position": snps["query_pos"],
            }))

            # Regions of the target that this background aligns to (for the gaps)
            for contig, rows in passing.groupby("ref"):
                if contig in aligned_on_target:
                    aligned_on_target[contig].extend(zip(
                        rows[["ref_start", "ref_end"]].min(axis=1),
                        rows[["ref_start", "ref_end"]].max(axis=1)))

            # Each background contig loses only the regions that it aligns with
            with self.open_fasta(query) as handle, open(output_fasta, "a") as out:
                for record in SeqIO.parse(handle, "fasta"):
                    if record.id in reference_names:
                        raise ValueError(
                            f"Sequence name {record.id} (in {original}) is also used by the "
                            "target or another background. Every sequence of the alignment "
                            "reference needs a unique name.")
                    reference_names.add(record.id)
                    background_rows.append((strain, str(original), record.id, len(record.seq)))

                    rows = passing[passing["query"].astype(str) == record.id]
                    aligned = merge_intervals(list(zip(
                        rows[["query_start", "query_end"]].min(axis=1),
                        rows[["query_start", "query_end"]].max(axis=1))))
                    masked = mask_sequence(str(record.seq), aligned)
                    logging.debug(f"{record.id}: {len(record.seq) - len(masked)} of "
                                  f"{len(record.seq)} bp align to the target and are masked.")
                    if not masked:
                        # An empty sequence would break the aligner's index
                        logging.info(f"{record.id} aligns to the target over its whole length "
                                     "and is left out of the alignment reference.")
                        continue
                    masked_record = deepcopy(record)
                    masked_record.seq = Seq(masked)
                    SeqIO.write(masked_record, out, "fasta")

        # 3. Gaps: the regions of each target contig that no background aligns to
        gaps = pd.DataFrame(
            [(contig, start, end)
             for contig, length in contigs.items()
             for start, end in complement_intervals(
                 merge_intervals(aligned_on_target[contig]), length)],
            columns=["contig", "start", "end"])

        markers = normalize_markers(pd.concat(markers, ignore_index=True)) \
            if markers else empty_markers()
        backgrounds = pd.DataFrame(background_rows, columns=BACKGROUND_COLUMNS)
        parameters = {"min_identity": self.min_identity, "min_length": self.min_length}

        save_prepare(outdir.joinpath("cleansweep.prepare.swp"), contigs, markers, gaps,
                     backgrounds, parameters)

        if not keep_tmp:
            shutil.rmtree(tmp_dir)

        return PrepareData(contigs=contigs, markers=markers, gaps=gaps, backgrounds=backgrounds,
                           has_backgrounds=len(queries) > 0, parameters=parameters,
                           path=str(outdir.joinpath("cleansweep.prepare.swp")))

    def passing_alignments(self, coords: pd.DataFrame) -> pd.DataFrame:
        """
        The alignments used for masking and for the gaps.

        Parameters
        ----------
        coords : pandas.DataFrame
            Output of :meth:`read_coords`.

        Returns
        -------
        pandas.DataFrame
            The rows with an identity of at least ``min_identity`` and an alignment length
            (the longer of the target and background lengths) of at least ``min_length``.
        """
        is_identical = coords["pct_identity"] >= self.min_identity * 100
        is_long = coords[["ref_aln_len", "query_aln_len"]].max(axis=1) >= self.min_length
        return coords[is_identical & is_long]

    def nucmer(self, reference: File, query: File, output: File) -> None:
        """
        Align a background FASTA (query) to the target (reference) with nucmer.

        Parameters
        ----------
        reference : str or Path
            Target FASTA (uncompressed).
        query : str or Path
            Background FASTA (uncompressed).
        output : str or Path
            Path of the .delta file to write.

        Raises
        ------
        RuntimeError
            If nucmer fails.
        """
        command = ["nucmer", str(reference), str(query), "-p",
                   str(output).removesuffix(".delta")]
        _run(command)

    def get_coords(self, delta: File, output: File) -> None:
        """
        Write the alignment coordinates of a .delta file (``show-coords -l -q -T``).

        Parameters
        ----------
        delta : str or Path
            nucmer .delta file.
        output : str or Path
            Output coords file.
        """
        result = _run(["show-coords", "-l", "-q", "-T", str(delta)])
        Path(output).write_text(result.stdout)

    def read_coords(self, file: File) -> pd.DataFrame:
        """
        Read a coords file written by :meth:`get_coords`.

        Parameters
        ----------
        file : str or Path
            Coords file.

        Returns
        -------
        pandas.DataFrame
            One row per alignment, with columns :data:`NUCMER_COORDS_HEADER` (1-based
            coordinates; a background start larger than its end means the reverse strand).
        """
        return _read_nucmer_table(Path(file).read_text(), NUCMER_COORDS_HEADER, "[S1]")

    def get_snps(self, delta: File) -> pd.DataFrame:
        """
        Markers between the target and a background (``show-snps -T -r``).

        Parameters
        ----------
        delta : str or Path
            nucmer .delta file.

        Returns
        -------
        pandas.DataFrame
            One row per marker, sorted by target position, with columns
            :data:`~cleansweep.prepare_data.NUCMER_SNPS_HEADER`: ``pos`` (1-based target
            position), ``ref`` and ``alt`` (target and background bases, "." for indels),
            ``query_pos``, ``ref_id`` (target contig) and ``query_id`` (background contig).
        """
        result = _run(["show-snps", "-T", "-r", str(delta)])
        return _read_nucmer_table(result.stdout, NUCMER_SNPS_HEADER, "[P1]")

    def open_fasta(self, file: File, mode: str = "r"):
        """
        Open a FASTA file for reading or writing as text, with gzip if it ends in ".gz".

        Parameters
        ----------
        file : str or Path
            FASTA path.
        mode : str
            "r", "w" or "a". Defaults to "r".

        Returns
        -------
        file object
        """
        if str(file).endswith(".gz"):
            return gzip.open(file, mode=mode + "t")
        return open(file, mode=mode)

    def _unzip_fastas(
        self,
        reference: File,
        queries: List[File],
        tmp_dir: Path,
    ) -> Tuple[File, List[File]]:
        """
        Unzip the gzipped input FASTAs into tmp_dir, because nucmer needs plain FASTA files.

        Returns
        -------
        tuple
            The paths to use for the reference and the queries (unzipped copies for gzipped
            inputs, the original paths otherwise).
        """
        def unzip(path: File) -> File:
            if not str(path).endswith(".gz"):
                return path
            unzipped = tmp_dir.joinpath(Path(path).name.removesuffix(".gz"))
            with self.open_fasta(path) as infile, open(unzipped, "w") as outfile:
                SeqIO.write(SeqIO.parse(infile, "fasta"), outfile, "fasta")
            return unzipped

        return unzip(reference), [unzip(query) for query in queries]


def background_strain_names(fastas: Sequence[File]) -> List[str]:
    """
    Name each background strain after its FASTA file.

    The name is the file name without ".gz" and a FASTA extension (see
    :data:`FASTA_EXTENSIONS`). Files with the same name get a numeric suffix (".2", ".3", ...),
    in order, so every strain has its own name.

    Parameters
    ----------
    fastas : sequence of str or Path
        Background FASTA paths, one per strain.

    Returns
    -------
    list of str
        One name per FASTA, in the same order.
    """
    names, seen = [], {}
    for fasta in fastas:
        name = Path(fasta).name.removesuffix(".gz")
        for extension in FASTA_EXTENSIONS:
            if name.lower().endswith(extension):
                name = name[:-len(extension)]
                break
        seen[name] = seen.get(name, 0) + 1
        names.append(name if seen[name] == 1 else f"{name}.{seen[name]}")
    return names


def merge_intervals(intervals: Sequence[Interval]) -> List[Interval]:
    """
    Merge intervals of integer positions that overlap or touch.

    Parameters
    ----------
    intervals : sequence of (int, int)
        Intervals (first, last), both included, in any order.

    Returns
    -------
    list of (int, int)
        Disjoint intervals covering the same positions, sorted, with no two touching (the
        next one starts at least 2 positions after the previous one ends).
    """
    merged = []
    for start, end in sorted((int(start), int(end)) for start, end in intervals):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def complement_intervals(intervals: Sequence[Interval], length: int) -> List[Interval]:
    """
    The positions from 1 to length that are outside every interval.

    Parameters
    ----------
    intervals : sequence of (int, int)
        Disjoint, sorted intervals (first, last), 1-based, both included (e.g., the output of
        :func:`merge_intervals`).
    length : int
        Length of the sequence.

    Returns
    -------
    list of (int, int)
        Intervals (first, last), 1-based, both included, sorted. Empty if the intervals cover
        the whole sequence.
    """
    gaps, next_start = [], 1
    for start, end in intervals:
        if start > next_start:
            gaps.append((next_start, min(start - 1, length)))
        next_start = max(next_start, end + 1)
    if next_start <= length:
        gaps.append((next_start, length))
    return [(start, end) for start, end in gaps if start <= end]


def mask_sequence(sequence: str, intervals: Sequence[Interval]) -> str:
    """
    Cut intervals out of a sequence, and join what is left.

    Parameters
    ----------
    sequence : str
        The sequence.
    intervals : sequence of (int, int)
        Disjoint, sorted intervals (first, last) to cut out, 1-based, both included.

    Returns
    -------
    str
        The bases outside the intervals, in order. Nothing is replaced with Ns.
    """
    kept = complement_intervals(intervals, len(sequence))
    return "".join(sequence[start - 1:end] for start, end in kept)


def _run(command: List[str]) -> subprocess.CompletedProcess:
    """Run a command, raising an error with its messages if it fails."""
    logging.debug(f"Running \"{' '.join(command)}\"...")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command \"{' '.join(command)}\" failed with return code "
                           f"{result.returncode}:\n{result.stderr}")
    return result


def _read_nucmer_table(text: str, columns: List[str], header_start: str) -> pd.DataFrame:
    """
    Read the tab-separated table of a show-coords or show-snps output.

    The table follows a few header lines (the input files, the program name, a blank line and
    the column names, which start with header_start). An output without alignments or markers
    has the header lines only, and gives an empty table.
    """
    import io

    lines = text.splitlines()
    header = next((n for n, line in enumerate(lines) if line.startswith(header_start)), None)
    rows = [line for line in lines[header + 1:] if line.strip()] if header is not None else []
    if not rows:
        return pd.DataFrame(columns=columns)
    # Sequence names and bases are text (a contig named "1" must not become a number)
    text_columns = {"ref", "alt", "ref_id", "query_id", "query"}
    return pd.read_csv(io.StringIO("\n".join(rows)), sep="\t", header=None, names=columns,
                       dtype={column: str for column in columns if column in text_columns})
