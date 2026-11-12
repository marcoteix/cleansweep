"""
Synthetic data for the tests: references, BAM files with correct MD tags, prepare files.

Two data sets are built:

- :func:`make_edge_bam`: a small BAM file with every edge case of the read rules (overlapping
  mates, indels, soft clips, MAPQ 0, low-quality bases, reads at both contig ends, skipped
  flags, an alignment without an MD tag and one with an MD tag that does not match its CIGAR).
  Used to check that the vectorized read counts are exact.
- :func:`make_sample`: a simulated plate sweep on a two-contig target, with a background strain
  that shares part of the target (with marker SNPs in one region and none in another), an
  unknown strain, and known target variants. Used for end-to-end tests of the filter.

Coordinates are 1-based unless stated otherwise.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pysam

from cleansweep.prepare_data import save_prepare

BASES = np.array(list("ACGT"))
CIGAR_CODES = {"M": 0, "I": 1, "D": 2, "N": 3, "S": 4, "H": 5, "P": 6, "=": 7, "X": 8}


def random_sequence(rng: np.random.Generator, length: int) -> str:
    """A random DNA sequence."""
    return "".join(rng.choice(BASES, size=length))


def other_base(base: str, rng: np.random.Generator) -> str:
    """A random base other than base."""
    return str(rng.choice([b for b in "ACGT" if b != base]))


def make_md(reference: str, start: int, cigar: List[Tuple[str, int]], read: str) -> str:
    """
    The MD tag of an alignment.

    Parameters
    ----------
    reference : str
        Reference sequence of the contig.
    start : int
        0-based reference position of the first aligned base.
    cigar : list of (str, int)
        CIGAR operations, e.g. [("S", 5), ("M", 95)].
    read : str
        Read sequence (with soft-clipped and inserted bases).

    Returns
    -------
    str
        The MD tag.
    """
    md, matches = [], 0
    ref_pos, read_pos = start, 0
    for op, length in cigar:
        if op in "M=X":
            for i in range(length):
                if read[read_pos + i] == reference[ref_pos + i]:
                    matches += 1
                else:
                    md.append(f"{matches}{reference[ref_pos + i]}")
                    matches = 0
            ref_pos += length
            read_pos += length
        elif op in "IS":
            read_pos += length
        elif op in "DN":
            md.append(f"{matches}^{reference[ref_pos:ref_pos + length]}")
            matches = 0
            ref_pos += length
    md.append(str(matches))
    return "".join(md)


def write_fasta(path: Path, contigs: Dict[str, str]) -> Path:
    """Write a FASTA file and index it."""
    with open(path, "w") as handle:
        for name, sequence in contigs.items():
            handle.write(f">{name}\n")
            for i in range(0, len(sequence), 80):
                handle.write(sequence[i:i + 80] + "\n")
    pysam.faidx(str(path))
    return path


@dataclass
class Alignment:
    """One alignment to write (see :func:`write_bam`)."""

    name: str
    contig: str
    start: int                      # 0-based
    cigar: List[Tuple[str, int]]
    sequence: str
    qualities: List[int]
    flag: int
    mapping_quality: int = 60
    mate_contig: Optional[str] = None
    mate_start: int = -1
    template_length: int = 0
    md: Optional[str] = "auto"      # "auto": computed; None: no MD tag; else: this value


def write_bam(path: Path, reference: Dict[str, str], alignments: List[Alignment],
              read_groups: Optional[List[dict]] = None) -> Path:
    """Write, sort and index a BAM file."""
    header = {"HD": {"VN": "1.6", "SO": "unsorted"},
              "SQ": [{"SN": name, "LN": len(seq)} for name, seq in reference.items()]}
    if read_groups:
        header["RG"] = read_groups
    contig_index = {name: i for i, name in enumerate(reference)}
    unsorted = path.with_suffix(".unsorted.bam")
    with pysam.AlignmentFile(str(unsorted), "wb", header=header) as out:
        for aln in alignments:
            segment = pysam.AlignedSegment(out.header)
            segment.query_name = aln.name
            segment.flag = aln.flag
            segment.reference_id = contig_index[aln.contig]
            segment.reference_start = aln.start
            segment.mapping_quality = aln.mapping_quality
            segment.cigartuples = [(CIGAR_CODES[op], length) for op, length in aln.cigar]
            segment.query_sequence = aln.sequence
            segment.query_qualities = pysam.qualitystring_to_array(
                "".join(chr(q + 33) for q in aln.qualities))
            if aln.mate_contig is not None:
                segment.next_reference_id = contig_index[aln.mate_contig]
                segment.next_reference_start = aln.mate_start
                segment.template_length = aln.template_length
            md = make_md(reference[aln.contig], aln.start, aln.cigar, aln.sequence) \
                if aln.md == "auto" else aln.md
            if md is not None:
                segment.set_tag("MD", md)
            out.write(segment)
    pysam.sort("-o", str(path), str(unsorted))
    unsorted.unlink()
    pysam.index(str(path))
    return path


def _pair(name, contig, start1, read1, start2, read2, quals1, quals2, cigar1=None, cigar2=None,
          mapq1=60, mapq2=60, extra_flags1=0, extra_flags2=0, md1="auto", md2="auto"):
    """Two mates: mate 1 forward at start1, mate 2 reverse at start2 (0-based)."""
    cigar1 = cigar1 or [("M", len(read1))]
    cigar2 = cigar2 or [("M", len(read2))]
    tlen = start2 + sum(n for op, n in cigar2 if op in "MDN=X") - start1
    return [
        Alignment(name, contig, start1, cigar1, read1, quals1, 0x1 | 0x2 | 0x20 | 0x40
                  | extra_flags1, mapq1, contig, start2, tlen, md1),
        Alignment(name, contig, start2, cigar2, read2, quals2, 0x1 | 0x2 | 0x10 | 0x80
                  | extra_flags2, mapq2, contig, start1, -tlen, md2),
    ]


def make_edge_bam(directory: Path, seed: int = 11) -> Tuple[Path, Dict[str, str]]:
    """
    A small BAM file with the edge cases of the read rules.

    Two contigs, E1 (1,200 bp) and E2 (800 bp). Read pairs of 60 bp mates with random inserts
    (some shorter than two reads, so the mates overlap), random mismatches (5%), random base
    qualities (2 to 40), and:

    - mates with an insertion or a deletion;
    - soft-clipped mates;
    - pairs with a MAPQ 0 mate;
    - reads at both ends of each contig;
    - secondary, supplementary, duplicate and QC-fail alignments (skipped);
    - an alignment without an MD tag, and one whose MD tag does not match its CIGAR;
    - a pair with three alignments.

    Returns
    -------
    tuple
        (BAM path, reference contigs).
    """
    rng = np.random.default_rng(seed)
    reference = {"E1": random_sequence(rng, 1200), "E2": random_sequence(rng, 800)}
    read_length = 60
    alignments = []

    def sample_read(contig: str, start: int, length: int) -> str:
        """Reference bases with 5% mismatches."""
        bases = list(reference[contig][start:start + length])
        for i in range(len(bases)):
            if rng.random() < 0.05:
                bases[i] = other_base(bases[i], rng)
        return "".join(bases)

    def quals(length: int) -> List[int]:
        return [int(q) for q in rng.integers(2, 41, size=length)]

    n = 0
    for contig, sequence in reference.items():
        length = len(sequence)
        for _ in range(140 if contig == "E1" else 90):
            n += 1
            name = f"pair{n}"
            insert = int(rng.integers(70, 220))
            start1 = int(rng.integers(0, length - insert + 1))
            start2 = start1 + insert - read_length
            kind = rng.random()
            read1 = sample_read(contig, start1, read_length)
            read2 = sample_read(contig, start2, read_length)
            cigar1 = cigar2 = None
            mapq1 = mapq2 = 60
            if kind < 0.08:
                # Insertion of 2 bases in mate 2
                read2 = read2[:30] + random_sequence(rng, 2) + read2[30:58]
                cigar2 = [("M", 30), ("I", 2), ("M", 28)]
            elif kind < 0.16:
                # Deletion of 3 bases in mate 1
                read1 = sample_read(contig, start1, 30) + sample_read(contig, start1 + 33, 30)
                cigar1 = [("M", 30), ("D", 3), ("M", 30)]
            elif kind < 0.24:
                # Soft clips
                read1 = random_sequence(rng, 5) + read1[5:]
                cigar1 = [("S", 5), ("M", 55)]
                alignments += _pair(name, contig, start1 + 5, read1, start2, read2,
                                    quals(60), quals(60), cigar1=cigar1)
                continue
            elif kind < 0.30:
                mapq2 = 0
            alignments += _pair(name, contig, start1, read1, start2, read2, quals(60),
                                quals(60), cigar1=cigar1, cigar2=cigar2, mapq1=mapq1,
                                mapq2=mapq2)

        # Reads at both ends of the contig
        for start in (0, 1, length - read_length, length - read_length - 1):
            n += 1
            alignments += _pair(f"pair{n}", contig, start, sample_read(contig, start, 60),
                                start, sample_read(contig, start, 60), quals(60), quals(60))

    # Skipped alignments, at E1:300-360
    for flag, label in [(0x100, "secondary"), (0x800, "supplementary"), (0x400, "duplicate"),
                        (0x200, "qcfail")]:
        alignments.append(Alignment(f"skip_{label}", "E1", 300, [("M", 60)],
                                    sample_read("E1", 300, 60), quals(60), flag))
    # No MD tag, and an MD tag that does not match the CIGAR
    alignments.append(Alignment("no_md", "E1", 400, [("M", 60)], sample_read("E1", 400, 60),
                                [30] * 60, 0, md=None))
    alignments.append(Alignment("bad_md", "E1", 410, [("M", 60)], sample_read("E1", 410, 60),
                                [30] * 60, 0, md="50"))
    # A pair with three alignments (a mate split in two, plus its partner)
    read = sample_read("E1", 600, 60)
    alignments += [
        Alignment("three", "E1", 600, [("M", 60)], read, quals(60), 0x1 | 0x40),
        Alignment("three", "E1", 640, [("M", 60)], sample_read("E1", 640, 60), quals(60),
                  0x1 | 0x80 | 0x10),
        Alignment("three", "E1", 700, [("M", 40)], sample_read("E1", 700, 40), quals(40),
                  0x1 | 0x80),
    ]

    path = write_bam(directory.joinpath("edge.bam"), reference, alignments)
    write_fasta(directory.joinpath("edge.fa"), reference)
    return path, reference


# ------------------------------------------------------------------------------------------
# A simulated plate sweep
# ------------------------------------------------------------------------------------------

#: Layout of the simulated target contig T1 (1-based, both included).
LINKAGE_REGION = (4001, 12000)   # shared with background strain bgA, with markers
DEPTH_REGION = (12001, 16000)    # shared with bgA, identical to the target (no markers)
UNKNOWN_REGION = (4001, 7600)    # shared with an unknown strain (1% random differences)


@dataclass
class Fragment:
    """A sequenced fragment: its source, where it maps, and its bases."""

    name: str
    contig: str       # contig of the alignment reference it maps to
    start: int        # 0-based position on that contig
    bases: str


@dataclass
class Simulation:
    """
    Genomes and fragments of a simulated plate sweep (see :func:`simulate`).

    Attributes
    ----------
    target_reference : dict
        The target's reference genome (T1, T2).
    background_reference : dict
        Background strain bgA's reference genome: ``bgA_1`` (its copy of T1 4001-16000, with
        the marker SNPs) and ``bgA_2`` (3 kb of its own).
    alignment_reference : dict
        The reference the reads align to: T1, T2 and bgA's own contig as B1.
    markers : pandas.DataFrame
        The marker SNPs (as prepare finds them).
    fragments : list of Fragment
        The fragments, mapped to the alignment reference.
    truth : dict
        Planted sites, name to (contig, position, ref, alt).
    """

    target_reference: Dict[str, str]
    background_reference: Dict[str, str]
    alignment_reference: Dict[str, str]
    markers: pd.DataFrame
    fragments: List[Fragment]
    truth: Dict[str, Tuple[str, int, str, str]]


def simulate(
    seed: int = 7,
    target_depth: int = 50,
    background_depth: int = 30,
    unknown_depth: int = 10,
    fragment: int = 300,
    read_length: int = 100,
) -> Simulation:
    """
    Simulate a plate sweep.

    The target has two contigs: T1 (20 kb) and T2 (5 kb). A background strain (bgA) shares
    two regions of T1 (see :data:`LINKAGE_REGION` and :data:`DEPTH_REGION`): its reference
    differs from the target's at a marker SNP every 40 bp in the first, and is identical to it
    in the second. bgA also has 3 kb of its own. An unknown strain (no reference) shares
    :data:`UNKNOWN_REGION` with 1% random differences. The gaps are T1 1-4000 and
    16001-20000, and all of T2.

    Planted sites (:attr:`Simulation.truth`), absent from the references:

    - ``linkage_variant`` T1:8000: the target carries the alt (LINKAGE, PASS);
    - ``linkage_neighbour`` T1:8300: another target variant within the window of T1:8000,
      so each is left out of the other's read likelihoods in pass 2;
    - ``linkage_multi`` T1:9000: half of the target's reads carry the alt (LINKAGE, MULTI);
    - ``linkage_background`` T1:7020: bgA carries an alt that is not a marker (FAIL);
    - ``depth_variant`` T1:14000: the target carries the alt (DEPTH, PASS);
    - ``depth_background`` T1:13500: bgA carries the alt (DEPTH, FAIL);
    - ``gap_variant`` T1:2000 and ``contig2_variant`` T2:2500: the target carries the alt in
      a gap, where no read carries the reference allele (LowRefBC).

    Reads are pairs of ``read_length`` bp from ``fragment`` bp fragments, with 0.2%
    sequencing errors.
    """
    rng = np.random.default_rng(seed)

    target = {"T1": random_sequence(rng, 20_000), "T2": random_sequence(rng, 5_000)}
    background_own = random_sequence(rng, 3_000)

    # --- bgA's reference: T1's linkage and depth regions, with a marker every 40 bp ---
    bg_reference_t1 = list(target["T1"])
    marker_rows = []
    for position in range(LINKAGE_REGION[0] + 20, LINKAGE_REGION[1], 40):
        alt = other_base(bg_reference_t1[position - 1], rng)
        marker_rows.append(("T1", position, bg_reference_t1[position - 1], alt, "B1", "bgA",
                            position))
        bg_reference_t1[position - 1] = alt
    markers = pd.DataFrame(marker_rows, columns=["contig", "position", "ref", "alt",
                                                 "background_contig", "background_strain",
                                                 "background_position"])

    # --- The sample's genomes: the references plus the planted variants ---
    truth = {}

    def plant(name: str, contig: str, position: int) -> str:
        ref = target[contig][position - 1]
        alt = other_base(ref, rng)
        truth[name] = (contig, position, ref, alt)
        return alt

    sample_target = {contig: list(seq) for contig, seq in target.items()}
    sample_target["T1"][8000 - 1] = plant("linkage_variant", "T1", 8000)
    sample_target["T1"][8300 - 1] = plant("linkage_neighbour", "T1", 8300)
    multi_alt = plant("linkage_multi", "T1", 9000)
    sample_target["T1"][14000 - 1] = plant("depth_variant", "T1", 14000)
    sample_target["T1"][2000 - 1] = plant("gap_variant", "T1", 2000)
    sample_target["T2"][2500 - 1] = plant("contig2_variant", "T2", 2500)
    sample_background = list(bg_reference_t1)
    sample_background[7020 - 1] = plant("linkage_background", "T1", 7020)
    sample_background[13500 - 1] = plant("depth_background", "T1", 13500)

    unknown = list(target["T1"])
    for position in range(UNKNOWN_REGION[0], UNKNOWN_REGION[1] + 1):
        if rng.random() < 0.01 and position != 7020:
            unknown[position - 1] = other_base(unknown[position - 1], rng)

    # --- Fragments ---
    fragments = []

    def sequence(source: str, contig: str, genome: List[str], first: int, last: int,
                 depth: int, alleles: Optional[Dict[int, Tuple[str, float]]] = None):
        """Fragments of genome[first-1:last], mapped to contig at the same positions."""
        n_fragments = int(depth * (last - first + 1) / (2 * read_length))
        for i in range(n_fragments):
            start = int(rng.integers(first - 1, last - fragment + 1))
            bases = list(genome[start:start + fragment])
            for position, (alt, fraction) in (alleles or {}).items():
                if start < position <= start + fragment and rng.random() < fraction:
                    bases[position - 1 - start] = alt
            bases = [other_base(b, rng) if rng.random() < 0.002 else b for b in bases]
            fragments.append(Fragment(f"{source}_{contig}_{i}", contig, start, "".join(bases)))

    sequence("target", "T1", sample_target["T1"], 1, 20_000, target_depth,
             alleles={9000: (multi_alt, 0.5)})
    sequence("target", "T2", sample_target["T2"], 1, 5_000, target_depth)
    sequence("bgA", "T1", sample_background, LINKAGE_REGION[0], DEPTH_REGION[1],
             background_depth)
    sequence("bgA", "B1", list(background_own), 1, 3_000, background_depth)
    sequence("unknown", "T1", unknown, UNKNOWN_REGION[0], UNKNOWN_REGION[1], unknown_depth)

    shared = "".join(bg_reference_t1[LINKAGE_REGION[0] - 1:DEPTH_REGION[1]])
    return Simulation(
        target_reference=target,
        background_reference={"bgA_1": shared, "bgA_2": background_own},
        alignment_reference={"T1": target["T1"], "T2": target["T2"], "B1": background_own},
        markers=markers,
        fragments=fragments,
        truth=truth,
    )


@dataclass
class SimulatedSample:
    """
    A simulated plate sweep written as a BAM file and a prepare file (see
    :func:`make_sample`).

    Attributes
    ----------
    directory : Path
        Where the files are.
    reference : Path
        Alignment reference (T1, T2 and B1).
    bam : Path
        Indexed BAM file.
    prepare : Path
        Version 2 prepare file.
    contigs : dict
        Target contig lengths.
    markers : pandas.DataFrame
        The markers of the prepare file.
    truth : dict
        Planted sites, name to (contig, position, ref, alt).
    """

    directory: Path
    reference: Path
    bam: Path
    prepare: Path
    contigs: Dict[str, int]
    markers: pd.DataFrame
    truth: Dict[str, Tuple[str, int, str, str]] = field(default_factory=dict)


def make_sample(directory: Path, seed: int = 7, read_groups: bool = False,
                **kwargs) -> SimulatedSample:
    """
    Simulate a plate sweep (see :func:`simulate`) and write it as an aligned BAM file
    (MAPQ 60, no indels, correct MD tags), the alignment reference and a version 2 prepare
    file, as prepare and align would.

    Parameters
    ----------
    directory : Path
        Output folder (created).
    seed : int
        Random seed. Defaults to 7.
    read_groups : bool
        Give the BAM file a read group with SM "simulated". Defaults to False.
    **kwargs
        Passed to :func:`simulate`.

    Returns
    -------
    SimulatedSample
        The files and the planted sites.
    """
    directory.mkdir(parents=True, exist_ok=True)
    simulation = simulate(seed=seed, **kwargs)
    read_length = kwargs.get("read_length", 100)

    alignments = []
    for frag in simulation.fragments:
        length = len(frag.bases)
        alignments.extend(_pair(frag.name, frag.contig, frag.start, frag.bases[:read_length],
                                frag.start + length - read_length, frag.bases[-read_length:],
                                [35] * read_length, [35] * read_length))

    reference_path = write_fasta(directory.joinpath("cleansweep.reference.fa"),
                                 simulation.alignment_reference)
    bam_path = write_bam(directory.joinpath("sample.bam"), simulation.alignment_reference,
                         alignments, read_groups=[{"ID": "rg1", "SM": "simulated"}]
                         if read_groups else None)

    contigs = {"T1": 20_000, "T2": 5_000}
    gaps = pd.DataFrame([("T1", 1, LINKAGE_REGION[0] - 1), ("T1", DEPTH_REGION[1] + 1, 20_000),
                         ("T2", 1, 5_000)], columns=["contig", "start", "end"])
    backgrounds = pd.DataFrame([("bgA", "bgA.fa", "B1", 3_000)],
                               columns=["strain", "fasta", "contig", "length"])
    prepare_path = directory.joinpath("cleansweep.prepare.swp")
    save_prepare(prepare_path, contigs, simulation.markers, gaps, backgrounds,
                 {"min_identity": 0.95, "min_length": 150})

    return SimulatedSample(directory=directory, reference=reference_path, bam=bam_path,
                           prepare=prepare_path, contigs=contigs, markers=simulation.markers,
                           truth=simulation.truth)


def reverse_complement(sequence: str) -> str:
    """The reverse complement of a DNA sequence."""
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


@dataclass
class CallInputs:
    """Inputs of ``cleansweep call`` for a simulated plate sweep (see :func:`make_call_inputs`)."""

    target: Path
    background: Path
    reads: Tuple[Path, Path]
    truth: Dict[str, Tuple[str, int, str, str]]


def make_call_inputs(directory: Path, seed: int = 7, **kwargs) -> CallInputs:
    """
    Simulate a plate sweep (see :func:`simulate`) and write the inputs of ``cleansweep call``:
    the target's FASTA, bgA's FASTA and paired FASTQ files (gzipped).

    Parameters
    ----------
    directory : Path
        Output folder (created).
    seed : int
        Random seed. Defaults to 7.
    **kwargs
        Passed to :func:`simulate`.

    Returns
    -------
    CallInputs
        The files and the planted sites.
    """
    import gzip

    directory.mkdir(parents=True, exist_ok=True)
    simulation = simulate(seed=seed, **kwargs)
    read_length = kwargs.get("read_length", 100)

    target = directory.joinpath("target.fa")
    background = directory.joinpath("bgA.fa")
    write_fasta(target, simulation.target_reference)
    write_fasta(background, simulation.background_reference)

    reads = (directory.joinpath("reads_1.fq.gz"), directory.joinpath("reads_2.fq.gz"))
    quality = "F" * read_length
    with gzip.open(reads[0], "wt") as out1, gzip.open(reads[1], "wt") as out2:
        for frag in simulation.fragments:
            out1.write(f"@{frag.name}/1\n{frag.bases[:read_length]}\n+\n{quality}\n")
            out2.write(f"@{frag.name}/2\n{reverse_complement(frag.bases[-read_length:])}\n+\n"
                       f"{quality}\n")
    return CallInputs(target=target, background=background, reads=reads,
                      truth=simulation.truth)
