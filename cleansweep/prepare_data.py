"""
The outputs of ``cleansweep prepare``, as read by the rest of CleanSweep.

``cleansweep prepare`` writes ``cleansweep.prepare.swp``, a dictionary saved with joblib. This
module reads both versions of that file into a :class:`PrepareData` object, and writes version 2.

Version 1 (CleanSweep ≤ 1.0) holds:

- ``"snps"``: the markers, the output of nucmer ``show-snps -T -r`` concatenated over the
  background FASTAs, with columns ``index, pos, ref, alt, query_pos, 1-6, ref_id, query_id``.
- ``"gaps"``: a DataFrame indexed by ``start`` (1-based) with an ``end`` column (1-based,
  included; -1 for the end of the contig). It has no contig names.
- ``"chrom"``: the names of the target's contigs.

Version 1 cannot describe a target with several contigs (its gaps have no contig names), so
reading a version 1 file of a multi-contig target raises an error.

Version 2 (CleanSweep 2) holds (see :func:`save_prepare`):

- ``"format_version"``: 2.
- ``"contigs"``: the target's contigs and their lengths, in the order of the target FASTA.
- ``"markers"``: one row per marker, with columns ``contig, position, ref, alt,
  background_contig, background_strain, background_position``.
- ``"gaps"``: one row per gap, with columns ``contig, start, end`` (1-based, both included).
- ``"backgrounds"``: one row per background contig, with columns ``strain, fasta, contig,
  length``.
- ``"parameters"``: the prepare options (``min_identity``, ``min_length``).
- ``"chrom"`` and ``"snps"``: the version 1 keys of the same name, for older readers.

A marker is a difference between the target reference and a background reference found by
nucmer: ``ref`` is the target's base and ``alt`` the background's. Indel markers have "." as
``ref`` or ``alt``.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd

from cleansweep.typing import File

#: Version of the prepare file written by this version of CleanSweep.
PREPARE_FORMAT_VERSION = 2

#: Columns of :attr:`PrepareData.markers`.
MARKER_COLUMNS = ["contig", "position", "ref", "alt", "background_contig", "background_strain",
                  "background_position"]

#: Columns of :attr:`PrepareData.gaps`.
GAP_COLUMNS = ["contig", "start", "end"]

#: Columns of :attr:`PrepareData.backgrounds`.
BACKGROUND_COLUMNS = ["strain", "fasta", "contig", "length"]

#: Columns of nucmer ``show-snps -T -r`` (the version 1 ``"snps"`` table, before ``index``).
NUCMER_SNPS_HEADER = ["pos", "ref", "alt", "query_pos", "1", "2", "3", "4", "5", "6", "ref_id",
                      "query_id"]


@dataclass
class PrepareData:
    """
    The outputs of ``cleansweep prepare``: the target's contigs, the markers and the gaps.

    Attributes
    ----------
    contigs : dict of str to int
        Target contig names and lengths (bp), in the order of the target FASTA.
    markers : pandas.DataFrame
        One row per marker, in the order nucmer reported them (background by background, then
        by position), with columns:

        - ``contig``: target contig.
        - ``position``: 1-based position on the target contig.
        - ``ref``, ``alt``: the target's base and the background's base ("." for an indel).
        - ``background_contig``: the background contig (nucmer's query sequence).
        - ``background_strain``: the background strain, i.e. the background FASTA the contig
          comes from. Version 1 files do not record it, so it is the background contig.
        - ``background_position``: 1-based position on the background contig.
    gaps : pandas.DataFrame
        Regions of the target that no background reference aligns to, with columns
        ``contig``, ``start`` and ``end`` (1-based, both included).
    backgrounds : pandas.DataFrame
        One row per background contig, with columns ``strain``, ``fasta``, ``contig`` and
        ``length``. Empty for version 1 files.
    has_backgrounds : bool
        Whether prepare was run with background references. False when only the target
        reference was given.
    format_version : int
        Version of the file that was read (1 or 2).
    parameters : dict
        The prepare options (version 2 only).
    path : str or None
        The file that was read, if any.
    """

    contigs: Dict[str, int]
    markers: pd.DataFrame
    gaps: pd.DataFrame
    backgrounds: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=BACKGROUND_COLUMNS))
    has_backgrounds: bool = True
    format_version: int = PREPARE_FORMAT_VERSION
    parameters: dict = field(default_factory=dict)
    path: Optional[str] = None

    @property
    def contig_names(self) -> list:
        """Target contig names, in order."""
        return list(self.contigs)

    @property
    def background_strains(self) -> list:
        """Background strains with at least one marker, in the order they first appear."""
        return list(pd.unique(self.markers["background_strain"]))

    def gap_length(self) -> pd.Series:
        """
        Total length of the gaps of each target contig.

        Returns
        -------
        pandas.Series
            Number of gap positions (bp) per target contig, indexed by contig (0 for contigs
            without gaps). Overlapping gaps are counted once.
        """
        lengths = {}
        for contig, length in self.contigs.items():
            contig_gaps = self.gaps[self.gaps["contig"] == contig]
            covered = np.zeros(length + 2, dtype=bool)
            for start, end in zip(contig_gaps["start"], contig_gaps["end"]):
                covered[max(int(start), 1):min(int(end), length) + 1] = True
            lengths[contig] = int(covered.sum())
        return pd.Series(lengths, name="gap_length", dtype=int)


def empty_markers() -> pd.DataFrame:
    """
    An empty marker table with the columns and types of :attr:`PrepareData.markers`.

    Returns
    -------
    pandas.DataFrame
        Empty DataFrame with columns :data:`MARKER_COLUMNS`.
    """
    return pd.DataFrame({
        "contig": pd.Series(dtype=str),
        "position": pd.Series(dtype=np.int64),
        "ref": pd.Series(dtype=str),
        "alt": pd.Series(dtype=str),
        "background_contig": pd.Series(dtype=str),
        "background_strain": pd.Series(dtype=str),
        "background_position": pd.Series(dtype=np.int64),
    })


def normalize_markers(markers: pd.DataFrame) -> pd.DataFrame:
    """
    Give a marker table the columns and types of :attr:`PrepareData.markers`, keeping its row
    order.

    Parameters
    ----------
    markers : pandas.DataFrame
        Marker table with at least the columns ``contig, position, ref, alt,
        background_contig`` and ``background_strain``. ``background_position`` is optional
        (set to -1 when missing).

    Returns
    -------
    pandas.DataFrame
        The markers with columns :data:`MARKER_COLUMNS` and a fresh RangeIndex.
    """
    if markers.empty:
        return empty_markers()
    markers = markers.copy()
    if "background_position" not in markers:
        markers["background_position"] = -1
    markers = markers[MARKER_COLUMNS].reset_index(drop=True)
    return markers.astype({"contig": str, "position": np.int64, "ref": str, "alt": str,
                           "background_contig": str, "background_strain": str,
                           "background_position": np.int64})


def save_prepare(
    path: File,
    contigs: Dict[str, int],
    markers: pd.DataFrame,
    gaps: pd.DataFrame,
    backgrounds: pd.DataFrame,
    parameters: Optional[dict] = None,
) -> None:
    """
    Write a version 2 prepare file (``cleansweep.prepare.swp``).

    Parameters
    ----------
    path : str or Path
        Output path.
    contigs : dict of str to int
        Target contig names and lengths, in order.
    markers : pandas.DataFrame
        Markers, with the columns of :attr:`PrepareData.markers` (see
        :func:`normalize_markers`).
    gaps : pandas.DataFrame
        Gaps, with columns ``contig, start, end`` (1-based, both included).
    backgrounds : pandas.DataFrame
        Background contigs, with columns ``strain, fasta, contig, length``. Empty if prepare
        was run without background references.
    parameters : dict, optional
        Prepare options to record. Defaults to an empty dict.
    """
    markers = normalize_markers(markers)
    gaps = gaps[GAP_COLUMNS].astype({"contig": str, "start": np.int64, "end": np.int64}) \
        .reset_index(drop=True)

    # The version 1 keys, for readers of the old format. "snps" has the columns of nucmer's
    # show-snps output; the columns that version 2 does not keep are set to -1
    legacy_snps = pd.DataFrame({
        "index": np.arange(len(markers)),
        "pos": markers["position"],
        "ref": markers["ref"],
        "alt": markers["alt"],
        "query_pos": markers["background_position"],
        **{column: -1 for column in ["1", "2", "3", "4", "5", "6"]},
        "ref_id": markers["contig"],
        "query_id": markers["background_contig"],
    })

    joblib.dump(
        {
            "format_version": PREPARE_FORMAT_VERSION,
            "contigs": dict(contigs),
            "markers": markers,
            "gaps": gaps,
            "backgrounds": backgrounds[BACKGROUND_COLUMNS].reset_index(drop=True),
            "parameters": dict(parameters or {}),
            "chrom": list(contigs),
            "snps": legacy_snps,
        },
        path,
        compress=3,
    )


def load_prepare(path: File, reference: Optional[File] = None) -> PrepareData:
    """
    Read a prepare file (``cleansweep.prepare.swp``) of either version.

    Parameters
    ----------
    path : str or Path
        Path to the prepare file.
    reference : str or Path, optional
        The reference FASTA the reads were aligned to (``cleansweep.reference.fa``). Only
        needed for version 1 files, which do not store the target's contig length: it is read
        from the FASTA index (.fai, created if missing). Defaults to None.

    Returns
    -------
    PrepareData
        The contigs, markers and gaps.

    Raises
    ------
    ValueError
        If the file is not a prepare file, if it is a version 1 file of a target with several
        contigs (re-run ``cleansweep prepare``), or if it is a version 1 file and no
        reference is given.
    FileNotFoundError
        If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prepare file {path} does not exist.")
    content = joblib.load(path)
    if not isinstance(content, dict):
        raise ValueError(f"{path} is not a CleanSweep prepare file.")

    version = content.get("format_version", 1)
    if version == 1:
        return _load_prepare_v1(content, path, reference)
    if version != PREPARE_FORMAT_VERSION:
        raise ValueError(f"{path} has prepare format version {version}, but this version of "
                         f"CleanSweep reads versions 1 and {PREPARE_FORMAT_VERSION}. Update "
                         "CleanSweep or re-run cleansweep prepare.")

    backgrounds = content["backgrounds"]
    return PrepareData(
        contigs=dict(content["contigs"]),
        markers=normalize_markers(content["markers"]),
        gaps=content["gaps"][GAP_COLUMNS].reset_index(drop=True),
        backgrounds=backgrounds,
        has_backgrounds=len(backgrounds) > 0,
        format_version=version,
        parameters=dict(content.get("parameters", {})),
        path=str(path),
    )


def _load_prepare_v1(content: dict, path: Path, reference: Optional[File]) -> PrepareData:
    """
    Convert the content of a version 1 prepare file (see :func:`load_prepare`).

    Version 1 gaps have no contig names, so they are given the target's single contig. Their
    end of -1 (the end of the contig) is replaced by the contig length, and ends beyond the
    contig are clipped to it. The gaps are otherwise kept as they are, so the positions drawn
    from them are those of CleanSweep ≤ 1.0 and of the prototype script.
    """
    for key in ["snps", "gaps", "chrom"]:
        if key not in content:
            raise ValueError(f"{path} is not a CleanSweep prepare file (no \"{key}\" entry).")

    chrom = list(content["chrom"])
    if len(chrom) != 1:
        raise ValueError(
            f"{path} is a prepare file of CleanSweep ≤ 1.0 for a target with {len(chrom)} "
            "contigs. That format cannot place the gaps on their contigs. Re-run "
            "`cleansweep prepare` with this version of CleanSweep to write the new format.")
    contig = chrom[0]

    if reference is None:
        raise ValueError(f"{path} is a prepare file of CleanSweep ≤ 1.0, which does not store "
                         "the length of the target's contig. Give the reference FASTA the "
                         "reads were aligned to (cleansweep.reference.fa).")
    contig_length = fasta_contig_lengths(reference, [contig])[contig]

    # Gaps: the end -1 is the end of the contig
    gaps_v1 = content["gaps"]
    ends = gaps_v1["end"].to_numpy(dtype=np.int64)
    ends = np.where(ends == -1, contig_length, np.minimum(ends, contig_length))
    gaps = pd.DataFrame({"contig": contig,
                         "start": gaps_v1.index.to_numpy(dtype=np.int64),
                         "end": ends})

    # Markers: the background strain is not recorded, so it is the background contig
    snps = content["snps"]
    if snps.empty:
        markers = empty_markers()
    else:
        markers = normalize_markers(pd.DataFrame({
            "contig": snps["ref_id"].astype(str).to_numpy(),
            "position": snps["pos"].to_numpy(dtype=np.int64),
            "ref": snps["ref"].astype(str).to_numpy(),
            "alt": snps["alt"].astype(str).to_numpy(),
            "background_contig": snps["query_id"].astype(str).to_numpy(),
            "background_strain": snps["query_id"].astype(str).to_numpy(),
            "background_position": snps["query_pos"].to_numpy(dtype=np.int64),
        }))

    return PrepareData(
        contigs={contig: contig_length},
        markers=markers,
        gaps=gaps,
        # Version 1 does not list the background references. Without backgrounds, it has no
        # markers (and its gaps cover the whole contig)
        has_backgrounds=not snps.empty,
        format_version=1,
        path=str(path),
    )


def fasta_contig_lengths(fasta: File, contigs: Optional[list] = None) -> Dict[str, int]:
    """
    Lengths of contigs of an indexed FASTA file. The index (.fai) is created if it is missing.

    Parameters
    ----------
    fasta : str or Path
        Path to the FASTA file (uncompressed or bgzip-compressed).
    contigs : list of str, optional
        Contigs to return. Defaults to every contig of the FASTA, in order.

    Returns
    -------
    dict of str to int
        Contig name to length.

    Raises
    ------
    ValueError
        If a requested contig is not in the FASTA file.
    """
    import pysam

    fasta = str(fasta)
    if not Path(fasta + ".fai").exists():
        pysam.faidx(fasta)
    with pysam.FastaFile(fasta) as handle:
        lengths = dict(zip(handle.references, handle.lengths))
    if contigs is None:
        return lengths
    missing = [contig for contig in contigs if contig not in lengths]
    if missing:
        raise ValueError(f"Contig(s) {', '.join(missing)} not found in {fasta}.")
    return {contig: lengths[contig] for contig in contigs}
