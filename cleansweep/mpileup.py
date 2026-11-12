"""
Allele depths at every position of the target, with bcftools mpileup.

The mpileup VCF gives, at every position of the target's contigs that reads cover, the number
of reads with each allele (FORMAT/AD) and the total depth (FORMAT/DP). Its options make it count
the same reads as the estimator where they can (see :func:`mpileup_command`). It is used to:

- pick the candidates: alt alleles with at least ``--min-alt-bc`` reads, at positions that are
  not marker sites;
- give the total depths written to the output VCF (DP, BC, RD, AD), and those used by the
  LowCov and LowRefBC rules.
"""

import io
import json
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd

from cleansweep.typing import File

#: Alignments skipped by bcftools mpileup: the same as the estimator's (see
#: :data:`cleansweep.reads.SKIP_FLAGS`).
MPILEUP_SKIP_FLAGS = "UNMAP,SECONDARY,QCFAIL,DUP,SUPPLEMENTARY"


def mpileup_command(
    bam_path: File,
    reference_path: File,
    region: str,
    output_path: File,
    min_base_quality: int = 13,
) -> List[str]:
    """
    The bcftools mpileup command writing the allele depths of a region.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    reference_path : str or Path
        Indexed FASTA the reads were aligned to.
    region : str
        Region to pile up, "contig:start-end" (1-based, both included).
    output_path : str or Path
        Output file (compressed BCF).
    min_base_quality : int
        Bases of lower quality (Phred) are not counted. Defaults to 13, the estimator's
        default.

    Returns
    -------
    list of str
        The command.
    """
    return [
        "bcftools", "mpileup",
        # The reference alleles come from the reference the reads were aligned to
        "--fasta-ref", str(reference_path),
        # Only the target strain's contigs are evaluated (which is also faster)
        "--regions", region,
        # SNPs only
        "--skip-indels",
        # The estimator's base-quality cut-off (bcftools' default is 1). Pilon in CleanSweep
        # alpha counted bases of quality < 13: at 1000x, about half of its candidates were
        # G>T/C>A error alleles from low-quality bases, none of them true
        "--min-BQ", str(min_base_quality),
        # Reads of any mapping quality are counted, so the depths count every read. Reads with
        # an ambiguous alignment are handled by the estimator: at candidates with markers it
        # leaves them out itself (--min-mapping-quality), and at candidates without markers it
        # makes no call where most reads map ambiguously (--min-mean-mapping-quality)
        "--min-MQ", "0",
        # Raw base qualities, as the estimator uses them. Base alignment quality (BAQ) lowers
        # the quality of bases in stretches with many mismatches, which is exactly where the
        # reads of background strains differ from the target
        "--no-BAQ",
        # Read pairs that are not properly paired are counted too. With competitive alignment,
        # a background read whose mate maps to the background's own contig is not properly
        # paired
        "--count-orphans",
        # Skip the alignments the estimator skips (bcftools' default keeps supplementary ones)
        "--skip-any-set", MPILEUP_SKIP_FLAGS,
        # Never subsample reads: the default (250 reads per position) is far below the depth
        # of samples at 1000x
        "--max-depth", "1000000",
        # Allele depths (one per allele, starting with the reference) and total depth.
        # Overlapping mates of a pair are counted once, as by the estimator: bcftools' overlap
        # detection is on unless --ignore-overlaps is given
        "--annotate", "FORMAT/AD,FORMAT/DP",
        "--output-type", "b",
        "--output", str(output_path),
        str(bam_path),
    ]


def split_regions(contigs: Dict[str, int], n_parts: int) -> List[Tuple[str, int, int]]:
    """
    Split each contig into n_parts regions of about the same length.

    Parameters
    ----------
    contigs : dict of str to int
        Contig names and lengths, in order.
    n_parts : int
        Regions per contig.

    Returns
    -------
    list of (str, int, int)
        (contig, start, end), 1-based, both included, in order.
    """
    regions = []
    for contig, length in contigs.items():
        bounds = np.linspace(0, length, num=max(n_parts, 1) + 1, dtype=int)
        regions += [(contig, int(start) + 1, int(end))
                    for start, end in zip(bounds[:-1], bounds[1:]) if end > start]
    return regions


def run_mpileup(
    bam_path: File,
    reference_path: File,
    contigs: Dict[str, int],
    output_path: File,
    min_base_quality: int = 13,
    threads: int = 1,
    reuse: bool = False,
) -> Path:
    """
    Write a VCF with the allele depths at every position of the target contigs that reads
    cover, with bcftools mpileup (see :func:`mpileup_command`).

    Each contig is split into ``threads`` regions of about the same length, which are piled up
    at the same time (one bcftools process each; the Python threads only wait for them) and
    then concatenated. A region still uses every read that overlaps it, so the output is the
    same as with one region per contig. The output is indexed.

    The commands are saved in a JSON file next to the VCF. With ``reuse``, an existing VCF
    written with the same commands is used as it is.

    Parameters
    ----------
    bam_path : str or Path
        Indexed BAM file.
    reference_path : str or Path
        FASTA the reads were aligned to. Its index (.fai) is created if missing.
    contigs : dict of str to int
        Target contig names and lengths.
    output_path : str or Path
        Output VCF (bgzip-compressed, ending in .vcf.gz).
    min_base_quality : int
        Minimum base quality, see :func:`mpileup_command`. Defaults to 13.
    threads : int
        bcftools mpileup processes run at the same time. Defaults to 1.
    reuse : bool
        Reuse an existing output written with the same commands. Defaults to False.

    Returns
    -------
    Path
        ``output_path``.

    Raises
    ------
    RuntimeError
        If a bcftools command fails.
    """
    import pysam

    output_path = Path(output_path)
    if not Path(f"{reference_path}.fai").exists():
        pysam.faidx(str(reference_path))

    regions = split_regions(contigs, threads)
    chunk_paths = [output_path.with_name(f"{output_path.name}.part{i}.bcf")
                   for i in range(len(regions))]
    mpileup_commands = [
        mpileup_command(bam_path, reference_path, f"{contig}:{start}-{end}", chunk_path,
                        min_base_quality)
        for (contig, start, end), chunk_path in zip(regions, chunk_paths)
    ]
    concat_command = ["bcftools", "concat", "--output-type", "z", "--output", str(output_path),
                      *map(str, chunk_paths)]
    index_command = ["bcftools", "index", "--force", str(output_path)]
    commands = {"mpileup": mpileup_commands, "concat": concat_command}

    commands_path = output_path.with_name(output_path.name + ".json")
    if reuse and output_path.exists() and commands_path.exists():
        with open(commands_path) as handle:
            if json.load(handle) == commands:
                logging.info(f"Reusing the mpileup VCF {output_path}, written with the same "
                             "commands.")
                if not Path(f"{output_path}.csi").exists():
                    _run(index_command)
                return output_path

    logging.info(f"Running bcftools mpileup on {len(regions)} region(s)...")
    with ThreadPoolExecutor(max_workers=max(threads, 1)) as pool:
        list(pool.map(_run, mpileup_commands))
    _run(concat_command)
    _run(index_command)

    for chunk_path in chunk_paths:
        chunk_path.unlink()

    with open(commands_path, "w") as handle:
        json.dump(commands, handle, indent=2)

    return output_path


def bcftools_query(
    vcf_path: File,
    query_format: str,
    include: Optional[str] = None,
    regions: Optional[str] = None,
) -> str:
    """
    Extract fields from a VCF with bcftools query.

    Parameters
    ----------
    vcf_path : str or Path
        VCF file.
    query_format : str
        Output format (``bcftools query --format``).
    include : str, optional
        Only records for which this expression is true (``--include``).
    regions : str, optional
        Only records in these regions, e.g. "chr1:1-100" (``--regions``; needs an index).

    Returns
    -------
    str
        The output of bcftools query.

    Raises
    ------
    RuntimeError
        If bcftools fails.
    """
    command = ["bcftools", "query", "--format", query_format]
    if include is not None:
        command += ["--include", include]
    if regions is not None:
        command += ["--regions", regions]
    return _run(command + [str(vcf_path)]).stdout


def read_mpileup_alleles(vcf_path: File, min_alt_depth: int = 1) -> pd.DataFrame:
    """
    Alt alleles of a VCF written by :func:`run_mpileup` with at least ``min_alt_depth`` reads,
    one row per position and alt allele.

    In the VCF, ALT lists the alt alleles seen in the reads, plus "<*>", which stands for any
    other allele (no reads). FORMAT/AD gives the reads with each allele, starting with the
    reference allele, in the same order.

    Parameters
    ----------
    vcf_path : str or Path
        VCF file.
    min_alt_depth : int
        Minimum reads with an alt allele. Defaults to 1.

    Returns
    -------
    pandas.DataFrame
        Columns ``contig``, ``position``, ``ref_allele``, ``alt_allele``, ``ref_depth``
        (reads with the reference allele), ``alt_depth`` (reads with the alt allele) and
        ``depth`` (FORMAT/DP: reads with a base of sufficient quality).
    """
    columns = ["contig", "position", "ref_allele", "alt_allele", "ref_depth", "alt_depth",
               "depth"]

    # Positions where some alt allele (the AD values after the first) has enough reads
    output = bcftools_query(
        vcf_path,
        query_format="%CHROM\t%POS\t%REF\t%ALT\t[%AD]\t[%DP]\n",
        include=f"MAX(FMT/AD[0:1-])>={min_alt_depth}",
    )
    if not output:
        return pd.DataFrame({"contig": pd.Series(dtype=str),
                             "position": pd.Series(dtype=np.int64),
                             "ref_allele": pd.Series(dtype=str),
                             "alt_allele": pd.Series(dtype=str),
                             "ref_depth": pd.Series(dtype=np.int64),
                             "alt_depth": pd.Series(dtype=np.int64),
                             "depth": pd.Series(dtype=np.int64)})

    sites = pd.read_csv(io.StringIO(output), sep="\t", header=None,
                        names=["contig", "position", "ref_allele", "alts", "allele_depths",
                               "depth"],
                        dtype={"contig": str, "ref_allele": str, "alts": str,
                               "allele_depths": str})

    # One row per alt allele. The first allele depth is the reference allele's
    allele_depths = sites.allele_depths.str.split(",")
    alleles = sites.assign(
        alt_allele=sites.alts.str.split(","),
        ref_depth=[int(depths[0]) for depths in allele_depths],
        alt_depth=[depths[1:] for depths in allele_depths],
    ).explode(["alt_allele", "alt_depth"])

    # "<*>" is not an allele seen in the reads
    alleles = alleles[alleles.alt_allele.ne("<*>")].astype({"alt_depth": int})

    return alleles.loc[alleles.alt_depth.ge(min_alt_depth), columns].reset_index(drop=True) \
        .astype({"position": np.int64, "ref_depth": np.int64, "alt_depth": np.int64,
                 "depth": np.int64})


def iter_sites(
    vcf_path: File,
    contig: str,
    start: int,
    end: int,
) -> Iterator[Tuple[int, str, Tuple[str, ...], Tuple[int, ...], int]]:
    """
    Iterate over the positions of a region of a VCF written by :func:`run_mpileup`.

    Parameters
    ----------
    vcf_path : str or Path
        Indexed VCF.
    contig : str
        Contig of the region.
    start, end : int
        1-based region, both included.

    Yields
    ------
    tuple
        (position, ref, alts, allele_depths, depth): the 1-based position, the reference
        allele, the alt alleles seen in the reads (without "<*>"), the reads with each allele
        (reference first, then the alts in the same order) and the total depth (FORMAT/DP).
    """
    import pysam

    with pysam.VariantFile(str(vcf_path)) as vcf:
        sample = vcf.header.samples[0]
        for record in vcf.fetch(contig, start - 1, end):
            data = record.samples[sample]
            allele_depths = data.get("AD")
            depth = data.get("DP")
            alts = record.alts or ()
            allele_depths = tuple(0 if value is None else int(value)
                                  for value in (allele_depths or (0,) * (len(alts) + 1)))
            kept = [i for i, alt in enumerate(alts) if alt != "<*>"]
            yield (record.pos, record.ref, tuple(alts[i] for i in kept),
                   (allele_depths[0],) + tuple(allele_depths[i + 1] for i in kept),
                   0 if depth is None else int(depth))


def _run(command: List[str]) -> subprocess.CompletedProcess:
    """Run a command, raising an error with its messages if it fails."""
    logging.debug(f"Running \"{' '.join(command)}\"...")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command \"{' '.join(command)}\" failed with return code "
                           f"{result.returncode}:\n{result.stderr}")
    return result
