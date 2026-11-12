"""
CleanSweep's VCF files: writing the output of ``cleansweep filter``, and reading VCFs.

The output VCF (``cleansweep.variants.vcf.gz``) has one sample column and FORMAT=GT only. It
has one line per alt allele at each position covered by reads (see
:func:`write_variants_vcf` and the outputs page of the documentation for every field):

- At a position with candidate alleles (or marker-site alleles with enough reads), or with
  alleles called by the estimator: one line per such allele.
- At any other position: one line, whose ALT is the most common non-reference base with at
  least one read ("." if there is none), with FILTER LowAltBC (or LowCov).

GT is 1 where the target carries the line's alt allele (FILTER PASS or LowRefBC), 0 where it
does not (FAIL, RefVar, LowAltBC), and "." where there is no call (LowCov, LowMQ, NoCall).
``bcftools view -f PASS,LowRefBC`` gives exactly the target's variants.

This module also keeps the reader of CleanSweep ≤ 1.0 VCFs (:class:`VCF`), which
``cleansweep collection`` uses for old files.
"""

from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from functools import partial
from io import StringIO
import logging
from pathlib import Path
import subprocess
import sys
from typing import Collection, Dict, List, Optional, Sequence, Tuple, Union
from warnings import warn

import numpy as np
import pandas as pd

from cleansweep.__version__ import __version__
from cleansweep.typing import File

_VCF_HEADER = ["chrom", "pos", "id", "ref", "alt", "qual", "filter", "info", "format", "sample"]

IUPAC_CODES = {
    "A": "A",
    "C": "C",
    "G": "G",
    "T": "T",
    "N": "N",
    "AG": "R",
    "CT": "Y",
    "CG": "S",
    "AT": "W",
    "GT": "K",
    "AC": "M",
    "CGT": "B",
    "AGT": "D",
    "ACT": "H",
    "ACG": "V",
    ".": ".",
    "-": "-",
}

#: Bases counted in BC, in order.
BASES = ("A", "C", "G", "T")

#: FILTER values of the output VCF, in the order they are assigned, with their descriptions.
FILTER_DEFINITIONS = {
    "LowCov": "Total depth (DP) is below --min-depth: no call",
    "LowRefBC": "The target carries this alt allele, and fewer than --min-ref-bc reads carry "
                "the reference allele: the target is taken not to carry the reference allele",
    "RefVar": "Marker site: the target carries the reference allele, and this alt allele is "
              "attributed to background strains",
    "LowAltBC": "Fewer than --min-alt-bc reads carry this alt allele: not evaluated, the target "
                "is taken not to carry it",
    "LowMQ": "No nearby markers, and the mean mapping quality at the position is below "
             "--min-mean-mapping-quality: no call",
    "NoCall": "The estimator could not decide: no reads left after the read filters, the "
              "allele depths fit neither hypothesis, or the depth model is unavailable",
    "FAIL": "Evaluated: the target does not carry this alt allele",
}

#: INFO fields of the output VCF: (Number, Type, Description).
INFO_DEFINITIONS = {
    "DP": ("1", "Integer", "Total depth: reads with a base of quality >= --min-base-quality, "
           "any mapping quality, overlapping mates counted once (bcftools mpileup FORMAT/DP)"),
    "BC": ("4", "Integer", "Total reads with A, C, G and T (from bcftools mpileup FORMAT/AD)"),
    "RD": ("1", "Integer", "Total reads with the reference allele"),
    "AD": ("1", "Integer", "Total reads with this alt allele"),
    "FDP": ("1", "Integer", "Filtered depth: the reads the estimator would use (base quality, "
            "mapping quality and soft-clip filters over the window). Only where counted"),
    "FRD": ("1", "Integer", "Filtered reads with the reference allele. Only where counted"),
    "FAD": ("1", "Integer", "Filtered reads with this alt allele. Only where counted"),
    "TRD": ("1", "Integer", "Reads assigned to the target with the reference allele, after the "
            "depth check. LINKAGE only"),
    "TAD": ("1", "Integer", "Reads assigned to the target with this alt allele, after the depth "
            "check. LINKAGE only"),
    "AF": ("1", "Float", "Estimated fraction of this alt allele in the target: the posterior "
           "mode (LINKAGE) or 0/1 (DEPTH)"),
    "AFLO": ("1", "Float", "Lower bound of the 95% credible interval of AF. LINKAGE only"),
    "AFHI": ("1", "Float", "Upper bound of the 95% credible interval of AF. LINKAGE only"),
    "RAF": ("1", "Float", "Estimated fraction of the reference allele in the target: the "
            "posterior mode (LINKAGE) or 0/1 (DEPTH)"),
    "PT": ("1", "Float", "DEPTH only: posterior probability that the target carries this alt "
           "allele, given the allele depths"),
    "MLOD": ("1", "Float", "log10 posterior odds that the site is multiallelic, from the depth "
             "check (>= 0: multiallelic). Only where 2+ alleles were predicted (LINKAGE)"),
    "MULTI": ("0", "Flag", "The target carries 2 or more alleles at this site (see TA)"),
    "TA": (".", "String", "The alleles the target carries at this site, reference included "
           "if carried"),
    "METHOD": ("1", "String", "How the site was decided: LINKAGE (SNP markers within the "
               "window, read assignment), DEPTH (no markers, allele-depth model) or MARKER "
               "(marker site, not estimated). Only at positions with candidate alleles"),
    "NMARK": ("1", "Integer", "SNP-marker positions within +/- window/2"),
    "NSTRAIN": ("1", "Integer", "Background strains with SNP markers within +/- window/2"),
    "NREADS": ("1", "Integer", "LINKAGE only: reads left after the read filters (the reads the "
               "read assignment used)"),
    "MMQ": ("1", "Float", "DEPTH only: mean mapping quality of the alignments at the position"),
    "MARKERSITE": ("0", "Flag", "The position is a marker site (the target and a background "
                   "reference differ here)"),
    "EXCL": ("1", "Integer", "LINKAGE only, sites re-estimated in pass 2: called positions "
             "within the window left out of the read likelihoods"),
}


# ------------------------------------------------------------------------------------------
# What to write at each candidate site
# ------------------------------------------------------------------------------------------

@dataclass
class OutputLine:
    """
    One line of the output VCF at a candidate site.

    Attributes
    ----------
    alt : str
        The alt allele.
    filter : str
        FILTER value.
    gt : str
        "1", "0" or ".".
    info : dict
        Allele-level INFO values (e.g. FAD, TAD, AF, AFLO, AFHI, PT). None values are left
        out.
    """

    alt: str
    filter: str
    gt: str
    info: Dict[str, object] = field(default_factory=dict)


@dataclass
class SiteOutput:
    """
    The lines of the output VCF at a candidate site.

    Attributes
    ----------
    position : int
        1-based position.
    method : str
        "LINKAGE", "DEPTH" or "MARKER".
    lines : list of OutputLine
        One per alt allele written.
    info : dict
        Site-level INFO values, repeated on every line (DP, BC, RD and AD are added from the
        mpileup VCF when writing). None values are left out.
    """

    position: int
    method: str
    lines: List[OutputLine]
    info: Dict[str, object] = field(default_factory=dict)


# ------------------------------------------------------------------------------------------
# Writing
# ------------------------------------------------------------------------------------------

def build_header(
    sample_name: str,
    contigs: Dict[str, int],
    reference: Optional[File] = None,
    command: Optional[str] = None,
    extra: Optional[Dict[str, str]] = None,
):
    """
    The header of the output VCF.

    Parameters
    ----------
    sample_name : str
        Name of the sample column.
    contigs : dict of str to int
        Target contig names and lengths (``##contig`` lines, in order).
    reference : str or Path, optional
        Reference FASTA (``##reference``).
    command : str, optional
        Command line (``##CleanSweepCommand``). Defaults to ``sys.argv``.
    extra : dict, optional
        More ``##CleanSweep<key>=<value>`` lines.

    Returns
    -------
    pysam.VariantHeader
        The header.
    """
    import pysam

    command = " ".join(sys.argv) if command is None else command
    header = pysam.VariantHeader()
    header.add_line(f"##fileDate={date.today().strftime('%Y%m%d')}")
    header.add_line(f"##source=CleanSweep v{__version__}")
    if reference is not None:
        header.add_line(f"##reference=file://{Path(reference).resolve()}")
    for contig, length in contigs.items():
        header.add_line(f"##contig=<ID={contig},length={length}>")
    header.add_line(f'##CleanSweepCommand="{command.replace(chr(34), chr(39))}"')
    header.add_line(f'##CleanSweepChrom="{",".join(contigs)}"')
    for key, value in (extra or {}).items():
        header.add_line(f'##CleanSweep{key}="{str(value).replace(chr(34), chr(39))}"')
    for name, description in FILTER_DEFINITIONS.items():
        header.add_line(f'##FILTER=<ID={name},Description="{description}">')
    for name, (number, kind, description) in INFO_DEFINITIONS.items():
        header.add_line(f'##INFO=<ID={name},Number={number},Type={kind},'
                        f'Description="{description}">')
    header.add_line('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype: 1 if the '
                    'target carries the alt allele, 0 if not, . if no call">')
    header.add_sample(sample_name)
    return header


def default_alt(ref: str, alts: Sequence[str], allele_depths: Sequence[int]) -> Optional[str]:
    """
    ALT of a position without candidate alleles: the most common non-reference base with at
    least one read, ties broken in A, C, G, T order.

    Parameters
    ----------
    ref : str
        Reference allele.
    alts : sequence of str
        Alt alleles of the mpileup VCF (without "<*>").
    allele_depths : sequence of int
        Reads per allele, reference first.

    Returns
    -------
    str or None
        The base, or None if no read carries a non-reference base.
    """
    best, best_depth = None, 0
    depth_of = dict(zip(alts, allele_depths[1:]))
    for base in BASES:
        if base != ref and depth_of.get(base, 0) > best_depth:
            best, best_depth = base, depth_of[base]
    return best


def base_counts(ref: str, alts: Sequence[str], allele_depths: Sequence[int]) -> Tuple[int, ...]:
    """
    Reads with A, C, G and T at a position, from the mpileup allele depths.

    Parameters
    ----------
    ref : str
        Reference allele.
    alts : sequence of str
        Alt alleles (without "<*>").
    allele_depths : sequence of int
        Reads per allele, reference first.

    Returns
    -------
    tuple of int
        (A, C, G, T).
    """
    depth_of = dict(zip([ref, *alts], allele_depths))
    return tuple(int(depth_of.get(base, 0)) for base in BASES)


@dataclass
class WriterSettings:
    """
    Settings of the VCF writer.

    Attributes
    ----------
    sample_name : str
        Sample column name.
    contigs : dict of str to int
        Target contigs and lengths.
    reference : str or None
        Reference FASTA.
    command : str
        Command line.
    extra : dict
        More header lines (see :func:`build_header`).
    min_depth : int
        Positions with a lower total depth are LowCov.
    variants_only : bool
        Write only the candidate sites.
    """

    sample_name: str
    contigs: Dict[str, int]
    reference: Optional[str]
    command: str
    extra: Dict[str, str]
    min_depth: int = 10
    variants_only: bool = False


def write_region(
    mpileup_vcf: File,
    part_path: File,
    contig: str,
    start: int,
    end: int,
    sites: Dict[int, SiteOutput],
    marker_sites: np.ndarray,
    settings: WriterSettings,
) -> Counter:
    """
    Write the output VCF lines of one region (a part of the output VCF).

    The mpileup VCF is read record by record (one per covered position). Candidate sites get
    their prepared lines; every other position gets one default line (see the module
    docstring), unless ``settings.variants_only``.

    Parameters
    ----------
    mpileup_vcf : str or Path
        Indexed mpileup VCF (see :func:`cleansweep.mpileup.run_mpileup`).
    part_path : str or Path
        Output part (bgzipped VCF).
    contig : str
        Contig of the region.
    start, end : int
        1-based region, both included.
    sites : dict of int to SiteOutput
        The candidate sites of the region, by position.
    marker_sites : numpy.ndarray
        Sorted marker-site positions of the contig.
    settings : WriterSettings
        Writer settings.

    Returns
    -------
    collections.Counter
        Counts of the lines written: ("lines", FILTER), ("calls", FILTER) for GT 1 lines,
        ("calls_method", METHOD), ("sites_method", METHOD) and ("multi", METHOD).
    """
    import pysam
    from cleansweep.mpileup import iter_sites

    header = build_header(settings.sample_name, settings.contigs, settings.reference,
                          settings.command, settings.extra)
    counts = Counter()
    sample = settings.sample_name
    marker_sites = set(int(position) for position in marker_sites
                       if start <= position <= end)

    with pysam.VariantFile(str(part_path), "wz", header=header) as out:

        def write(position, ref, alt, filter_value, gt, info):
            # pysam needs two alleles: "." is written as the missing ALT (no alt allele)
            record = out.new_record(contig=contig, start=position - 1, stop=position,
                                    alleles=(ref, alt if alt is not None else "."),
                                    filter=filter_value)
            for key, value in info.items():
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    continue
                record.info[key] = value
            record.samples[sample]["GT"] = (None,) if gt == "." else (int(gt),)
            out.write(record)
            counts[("lines", filter_value)] += 1
            if gt == "1":
                counts[("calls", filter_value)] += 1

        for position, ref, alts, allele_depths, depth in iter_sites(mpileup_vcf, contig,
                                                                     start, end):
            site_info = {
                "DP": depth,
                "BC": base_counts(ref, alts, allele_depths),
                "RD": allele_depths[0],
                "MARKERSITE": True if position in marker_sites else None,
            }
            depth_of = dict(zip(alts, allele_depths[1:]))
            site = sites.get(position)

            if site is not None:
                counts[("sites_method", site.method)] += 1
                if site.info.get("MULTI"):
                    counts[("multi", site.method)] += 1
                for line in site.lines:
                    if line.gt == "1":
                        counts[("calls_method", site.method)] += 1
                    write(position, ref, line.alt, line.filter, line.gt,
                          {**site_info, "AD": int(depth_of.get(line.alt, 0)),
                           **site.info, **line.info})
                continue

            if settings.variants_only:
                continue

            # A position without candidate alleles: one line
            alt = default_alt(ref, alts, allele_depths)
            if depth < settings.min_depth:
                write(position, ref, alt, "LowCov", ".", {
                    **site_info, "AD": int(depth_of.get(alt, 0)) if alt else None})
            else:
                write(position, ref, alt, "LowAltBC", "0", {
                    **site_info, "AD": int(depth_of.get(alt, 0)) if alt else None,
                    "TA": (ref,)})

    return counts


def write_variants_vcf(
    mpileup_vcf: File,
    output: File,
    sites: Dict[str, Dict[int, SiteOutput]],
    marker_sites: Dict[str, np.ndarray],
    settings: WriterSettings,
    tmp_dir: File,
    threads: int = 1,
) -> Counter:
    """
    Write the output VCF, bgzipped and indexed (.tbi).

    The all-sites VCF has a line per covered position (about 5 million for a 5 Mb genome),
    so it is streamed: each contig is split into ``threads`` regions, each region is written
    to its own part by a worker process (reading the mpileup VCF record by record), and the
    parts are concatenated.

    Parameters
    ----------
    mpileup_vcf : str or Path
        Indexed mpileup VCF.
    output : str or Path
        Output VCF (.vcf.gz).
    sites : dict
        Candidate sites, as {contig: {position: SiteOutput}}.
    marker_sites : dict
        Sorted marker-site positions of each contig.
    settings : WriterSettings
        Writer settings.
    tmp_dir : str or Path
        Directory for the parts.
    threads : int
        Worker processes. Defaults to 1.

    Returns
    -------
    collections.Counter
        Counts of the lines written (see :func:`write_region`).
    """
    from joblib import Parallel, delayed
    from cleansweep.mpileup import split_regions

    tmp_dir = Path(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    regions = split_regions(settings.contigs, threads)
    part_paths = [tmp_dir.joinpath(f"variants.part{i}.vcf.gz") for i in range(len(regions))]

    tasks = []
    for (contig, start, end), part_path in zip(regions, part_paths):
        contig_sites = sites.get(contig, {})
        region_sites = {position: site for position, site in contig_sites.items()
                        if start <= position <= end}
        tasks.append(delayed(write_region)(
            mpileup_vcf, part_path, contig, start, end, region_sites,
            marker_sites.get(contig, np.zeros(0, dtype=np.int64)), settings))

    counts = Counter()
    for region_counts in Parallel(n_jobs=threads)(tasks):
        counts.update(region_counts)

    # The parts have the same header, so they can be joined without decompressing them
    _run(["bcftools", "concat", "--naive", "--output", str(output), *map(str, part_paths)])
    _run(["bcftools", "index", "--tbi", "--force", str(output)])
    for part_path in part_paths:
        part_path.unlink()

    return counts


# ------------------------------------------------------------------------------------------
# Reading CleanSweep 2 VCFs
# ------------------------------------------------------------------------------------------

#: Columns of :func:`read_variants`, with their bcftools query fields and types.
_QUERY_FIELDS = [
    ("chrom", "%CHROM", str), ("pos", "%POS", int), ("ref", "%REF", str),
    ("alt", "%ALT", str), ("filter", "%FILTER", str), ("gt", "[%GT]", str),
    ("DP", "%INFO/DP", float), ("BC", "%INFO/BC", str), ("RD", "%INFO/RD", float),
    ("AD", "%INFO/AD", float), ("FDP", "%INFO/FDP", float), ("FRD", "%INFO/FRD", float),
    ("FAD", "%INFO/FAD", float), ("TRD", "%INFO/TRD", float), ("TAD", "%INFO/TAD", float),
    ("AF", "%INFO/AF", float), ("AFLO", "%INFO/AFLO", float), ("AFHI", "%INFO/AFHI", float),
    ("RAF", "%INFO/RAF", float), ("PT", "%INFO/PT", float), ("MLOD", "%INFO/MLOD", float),
    ("MULTI", "%INFO/MULTI", str), ("TA", "%INFO/TA", str), ("METHOD", "%INFO/METHOD", str),
    ("NMARK", "%INFO/NMARK", float), ("NSTRAIN", "%INFO/NSTRAIN", float),
    ("NREADS", "%INFO/NREADS", float), ("MMQ", "%INFO/MMQ", float),
    ("MARKERSITE", "%INFO/MARKERSITE", str), ("EXCL", "%INFO/EXCL", float),
]


def is_cleansweep2_vcf(path: File) -> bool:
    """
    Whether a VCF was written by CleanSweep 2 (its header defines the TA INFO field).

    Parameters
    ----------
    path : str or Path
        VCF file.

    Returns
    -------
    bool
    """
    header = _run(["bcftools", "view", "--header-only", str(path)]).stdout
    return "##INFO=<ID=TA," in header


def read_variants(
    path: File,
    include: Optional[str] = None,
    regions: Optional[str] = None,
) -> pd.DataFrame:
    """
    Read a CleanSweep 2 VCF into a DataFrame, one row per line (lines are never collapsed).

    Parameters
    ----------
    path : str or Path
        VCF written by ``cleansweep filter``.
    include : str, optional
        Only lines for which this bcftools expression is true (e.g. ``'INFO/METHOD!="."'``).
    regions : str, optional
        Only lines in these regions (needs the index).

    Returns
    -------
    pandas.DataFrame
        Columns ``chrom, pos, ref, alt, filter, gt`` and one per INFO field (see
        :data:`INFO_DEFINITIONS`), with NaN where a field is missing. ``MULTI`` and
        ``MARKERSITE`` are booleans; ``TA`` is the comma-separated string.
    """
    from cleansweep.mpileup import bcftools_query

    query_format = "\t".join(field for _, field, _ in _QUERY_FIELDS) + "\n"
    output = bcftools_query(path, query_format, include=include, regions=regions)
    names = [name for name, _, _ in _QUERY_FIELDS]
    if not output:
        return pd.DataFrame(columns=names)

    table = pd.read_csv(StringIO(output), sep="\t", header=None, names=names,
                        na_values=["."], keep_default_na=False,
                        dtype={name: kind for name, _, kind in _QUERY_FIELDS
                               if kind is str})
    # GT and ALT "." are values, not missing
    table["gt"] = table["gt"].fillna(".")
    table["alt"] = table["alt"].fillna(".")
    for flag in ["MULTI", "MARKERSITE"]:
        table[flag] = table[flag].fillna("0").astype(str).ne("0")
    return table


# ------------------------------------------------------------------------------------------
# Reading CleanSweep ≤ 1.0 VCFs (used by cleansweep collection for old files)
# ------------------------------------------------------------------------------------------

@dataclass
class VCF:
    """
    Reader of Pilon-style VCFs, as written by CleanSweep ≤ 1.0.

    Parameters
    ----------
    file : str or Path
        VCF file (compressed or not).
    """

    file: File

    def __post_init__(self):

        if isinstance(self.file, Path):
            self.file = str(self.file)

    def read(
        self,
        chrom: Union[str, None, List],
        filters: Union[Collection[str], None] = None,
        include: Union[str, None] = None,
        exclude: Union[str, None] = None,
        add_base_counts: bool = True,
    ) -> pd.DataFrame:
        """
        Read a VCF with bcftools into a DataFrame, one row per line. Indels are left out.

        Parameters
        ----------
        chrom : str, list of str or None
            Keep these contigs only. None keeps every contig.
        filters : collection of str, optional
            Keep the lines with these FILTER values only.
        include : str, optional
            bcftools expression of the lines to keep.
        exclude : str, optional
            bcftools expression of the lines to leave out.
        add_base_counts : bool
            Add columns parsed from INFO: ``base_counts`` (BC), ``mapq`` (MQ), ``depth``
            (DP), ``p_alt`` (CSP), ``ref_bc`` and ``alt_bc``. Defaults to True.

        Returns
        -------
        pandas.DataFrame
            The VCF lines, with lower-case column names.
        """
        filters_cmd = ["-f"] + list(filters) if filters is not None else []
        include_cmd = ["-i"] + list(include) if include is not None else []
        exclude_cmd = ["-e"] + list(exclude) if exclude is not None else []
        command = ["bcftools", "view"] + filters_cmd + include_cmd + exclude_cmd \
            + ["-O", "v", self.file]

        logging.info(f"Running \"{' '.join(command)}\"...")
        rc = subprocess.run(command, stdout=subprocess.PIPE)

        if rc.returncode != 0:
            msg = f"Filtering the VCF file in {self.file} with bcftools failed. Got return " \
                  f"code {rc.returncode}. Command: '{' '.join(command)}'."
            logging.error(msg)
            raise RuntimeError(msg)

        self.vcf = pd.read_csv(StringIO(rc.stdout.decode("utf-8")), sep="\t", comment="#",
                               header=None)

        self.vcf.columns = [
            x for x in rc.stdout.decode("utf-8").split("\n") if x.startswith("#")
        ][-1].split("\t")

        self.vcf.columns = [
            (x.removeprefix("#").lower() if x.removeprefix("#").lower() in _VCF_HEADER
             else x.removeprefix("#"))
            for x in self.vcf.columns
        ]

        if chrom:
            if isinstance(chrom, str):
                chrom = [chrom]
            self.vcf = self.vcf[self.vcf.chrom.isin(chrom)]

        self.vcf = self.exclude_indels(self.vcf)
        if add_base_counts:
            self.vcf = self.add_info_columns(self.vcf)

        return self.vcf

    def get_header(self) -> str:
        """
        The header of the VCF.

        Returns
        -------
        str
            The header lines.
        """
        return _run(["bcftools", "view", str(self.file), "-h"]).stdout

    def exclude_indels(self, vcf: Union[None, pd.DataFrame] = None) -> pd.DataFrame:
        """Leave out the lines whose REF or ALT is longer than one base."""
        if vcf is None:
            inplace = True
            vcf = self.vcf
        else:
            inplace = False

        vcf = vcf[vcf.ref.str.len().eq(1) & vcf.alt.str.len().eq(1)]
        if inplace:
            self.vcf = vcf
        return vcf

    def add_info_columns(self, vcf: pd.DataFrame) -> pd.DataFrame:
        """
        Add the base counts, mapping quality, depth and CleanSweep score parsed from INFO.

        Parameters
        ----------
        vcf : pandas.DataFrame
            Output of :meth:`read` without these columns.

        Returns
        -------
        pandas.DataFrame
            With columns ``base_counts``, ``mapq``, ``depth``, ``p_alt``, ``alt_bc`` and
            ``ref_bc``. An ALT of "." is replaced by the most common non-reference base.
        """
        if not hasattr(vcf, "base_counts"):
            vcf = vcf.assign(base_counts=vcf["info"]
                             .apply(partial(get_info_value, tag="BC", dtype=str)))

        if not hasattr(vcf, "mapq"):
            vcf = vcf.assign(mapq=vcf["info"]
                             .apply(partial(get_info_value, tag="MQ", dtype=int)))

        if not hasattr(vcf, "depth"):
            vcf = vcf.assign(depth=vcf["info"]
                             .apply(partial(get_info_value, tag="DP", dtype=int)))

        if not hasattr(vcf, "p_alt"):
            vcf = vcf.assign(p_alt=vcf["info"].apply(
                lambda x: (get_info_value(x, tag="CSP", dtype=int)
                           if "CSP=" in x and x != "." else pd.NA)))

        # If a line has no alt allele, take the most common non-reference base
        vcf.loc[vcf.alt.eq("."), "alt"] = vcf[vcf.alt.eq(".")].apply(
            lambda x: self._alt_from_base_counts(x.base_counts, x.ref), axis=1)

        return vcf.assign(
            alt_bc=vcf.apply(lambda x: self.extract_base_counts(x.base_counts, x.alt), axis=1),
            ref_bc=vcf.apply(lambda x: self.extract_base_counts(x.base_counts, x.ref), axis=1),
        )

    def extract_base_counts(self, base_counts: str, nucleotide: str) -> int:
        """Reads with a base, from a BC string ("A,C,G,T" counts)."""
        bases = {"A": 0, "C": 1, "G": 2, "T": 3}
        if isinstance(nucleotide, str) and nucleotide in bases:
            return int(base_counts.split(",")[bases[nucleotide]])
        warn(f"Got unknown base {nucleotide}. Setting base count to 0.")
        return 0

    def _alt_from_base_counts(self, base_counts: str, ref: str) -> str:
        """The most common non-reference base, from a BC string."""
        bc = [int(x) if b != ref else -1 for x, b in zip(base_counts.split(","), BASES)]
        return BASES[int(np.argmax(bc))]


def get_info_value(s: str, tag: str, delim: str = ";", dtype=float):
    """
    Value of an INFO tag in an INFO string.

    Parameters
    ----------
    s : str
        The INFO string.
    tag : str
        The tag.
    delim : str
        Separator of the INFO fields. Defaults to ";".
    dtype : type
        Type of the value. Defaults to float.

    Returns
    -------
    object or None
        The value, or None if the tag is missing or cannot be converted.
    """
    if tag not in s:
        return None
    str_value = s.split(tag + "=")[-1].split(delim)[0]
    try:
        return dtype(str_value)
    except (TypeError, ValueError):
        return None


def _run(command: List[str]) -> subprocess.CompletedProcess:
    """Run a command, raising an error with its messages if it fails."""
    logging.debug(f"Running \"{' '.join(command)}\"...")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command \"{' '.join(command)}\" failed with return code "
                           f"{result.returncode}:\n{result.stderr}")
    return result
