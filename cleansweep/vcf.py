"""Reading and writing VCF files.

Reading goes through ``bcftools view``, so compressed and uncompressed VCF files
are both supported and records can be selected with bcftools expressions. VCF
records are held in :class:`pandas.DataFrame` objects with one row per record
and lower-case column names (``chrom``, ``pos``, ``id``, ``ref``, ``alt``,
``qual``, ``filter``, ``info``, ``format`` and one column per sample).
"""
from datetime import date
from functools import partial
import re
import sys
import pandas as pd
import subprocess
from typing import List, Union, Collection
import numpy as np
from dataclasses import dataclass
from pathlib import Path
import logging
from io import StringIO
from warnings import warn
from cleansweep.typing import File
from cleansweep.__version__ import __version__

#: Names of the eight fixed VCF columns plus the sample column, in file order.
_VCF_HEADER = ["chrom", "pos", "id", "ref", "alt", "qual", "filter", "info", "format", "sample"]

#: IUPAC nucleotide codes, keyed by the sorted bases they stand for.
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

#: Header lines describing the FILTER and INFO fields that CleanSweep writes.
#: Lines whose ID is already declared in the input header are not added again.
CLEANSWEEP_HEADER_LINES = [
    "##FILTER=<ID=RefVar,Description=\"Variant also present in the references\">",
    "##FILTER=<ID=FAIL,Description=\"Alternate allele depth does not match the overall depth of coverage\">",
    "##FILTER=<ID=LowAltBC,Description=\"Alternate allele depth is too low\">",
    "##FILTER=<ID=LowCov,Description=\"Coverage is too low\">",
    "##INFO=<ID=BC,Number=4,Type=Integer,Description=\"Base counts\">",
    "##INFO=<ID=CSP,Number=1,Type=Float,Description=\"CleanSweep likelihood ratio for a variant being present in the query strain, log transformed\">",
    "##INFO=<ID=RD,Number=1,Type=Integer,Description=\"Reference allele base count\">",
    "##INFO=<ID=AD,Number=R,Type=Integer,Description=\"Base counts of the REF and ALT alleles\">",
    "##INFO=<ID=PILON,Number=.,Type=String,Description=\"Original Pilon/variant caller FILTER flags, separated by commas\">"
]

@dataclass
class VCF:
    """A VCF file read with bcftools.

    Parameters
    ----------
    file : File
        Path to the VCF file (plain text, bgzip-compressed, or BCF). Reading a
        region of the file requires an index (``bcftools index``).

    Attributes
    ----------
    vcf : pandas.DataFrame
        Records of the last call to :meth:`read`.
    """

    file: File

    def __post_init__(self):

        if isinstance(self.file, Path): self.file = str(self.file)

    def read(
        self,
        chrom: Union[str, None, List],
        filters: Union[Collection[str], str, None] = None,
        include: Union[str, None]=None,
        exclude: Union[str, None]=None,
        add_base_counts: bool = True,
        filter_indels: bool = True,
    ) -> pd.DataFrame:
        """Read the records of the VCF file into a DataFrame.

        Records are selected with ``bcftools view``, then optionally restricted to
        some contigs, stripped of indels, and annotated with allele depths.

        Parameters
        ----------
        chrom : str, list of str or None
            Keep only records on these contigs. If None or empty, keeps records
            on all contigs.
        filters : str, collection of str or None, optional
            Keep only records with at least one of these flags in the FILTER
            column (``bcftools view -f``). If None, keeps all records. Defaults
            to None.
        include : str or None, optional
            bcftools expression selecting the records to keep
            (``bcftools view -i``). If None, no expression is applied. Defaults to
            None.
        exclude : str or None, optional
            bcftools expression selecting the records to drop
            (``bcftools view -e``). If None, no expression is applied. Defaults to
            None.
        add_base_counts : bool, optional
            If True, adds allele depth and mapping quality columns with
            :meth:`add_info_columns`. Requires a Pilon-style ``BC`` INFO tag.
            Defaults to True.
        filter_indels : bool, optional
            If True, drops records whose REF or ALT is longer than one base.
            Defaults to True.

        Returns
        -------
        pandas.DataFrame
            One row per record. The fixed VCF columns have lower-case names and
            sample columns keep the name declared in the header (except a sample
            named ``SAMPLE``, which becomes ``sample``). Empty, but with the same
            columns, if no record is selected.

        Raises
        ------
        TypeError
            If ``include`` or ``exclude`` is not a string.
        RuntimeError
            If bcftools fails.
        """

        if isinstance(filters, str): filters = [filters]

        for name, expression in (("include", include), ("exclude", exclude)):
            if expression is not None and not isinstance(expression, str):
                raise TypeError(
                    f"{name} must be a single bcftools expression (a string), got {type(expression)}."
                )

        filters_cmd = ["-f", ",".join(filters)] if filters is not None else []
        include_cmd = ["-i", include] if include is not None else []
        exclude_cmd = ["-e", exclude] if exclude is not None else []
        command = ["bcftools", "view"] + filters_cmd + include_cmd + exclude_cmd + ["-O", "v", self.file]

        # Run command
        logging.info(f"Running \"{' '.join(command)}\"...")
        rc = subprocess.run(command, stdout=subprocess.PIPE)

        if rc.returncode != 0:
            msg = f"Filtering the VCF file in {self.file} with bcftools failed. Got return \
code {rc.returncode}. Command: \'{' '.join(command)}\'."
            logging.error(msg)
            logging.error("stout dump:")
            logging.error(rc.stdout)
            raise RuntimeError(msg)

        # Derive column names from the last # header line before parsing data,
        # so an all-header response (no data records) can still return a typed
        # empty DataFrame rather than raising EmptyDataError.
        raw_cols = [
            x for x in rc.stdout.decode("utf-8").split("\n") if x.startswith("#")
        ][-1].split("\t")
        columns = [
            (
                x.removeprefix("#").lower()
                if x.removeprefix("#").lower() in _VCF_HEADER
                else x.removeprefix("#")
            ) for x in raw_cols
        ]

        try:
            self.vcf = pd.read_csv(
                StringIO(rc.stdout.decode("utf-8")),
                sep="\t",
                comment="#",
                header=None,
            )
            self.vcf.columns = columns
        except pd.errors.EmptyDataError:
            self.vcf = pd.DataFrame(columns=columns)

        # Keep variants in the query
        if chrom:
            if isinstance(chrom, str): chrom = [chrom]
            self.vcf = self.vcf[self.vcf.chrom.isin(chrom)]

        if filter_indels:
            self.vcf = self.exclude_indels(self.vcf)
        if add_base_counts:
            self.vcf = self.add_info_columns(self.vcf)

        return self.vcf

    def get_header(
        self
    ) -> str:
        """Return the header of the VCF file.

        Returns
        -------
        str
            All header lines (``##`` meta-information lines and the ``#CHROM``
            line), as printed by ``bcftools view -h``, ending with a newline.

        Raises
        ------
        RuntimeError
            If bcftools fails.
        """

        command = ["bcftools", "view", str(self.file), "-h"]

        # Run command
        logging.info(f"Running \"{' '.join(command)}\"...")
        rc = subprocess.run(command, stdout=subprocess.PIPE)

        if rc.returncode != 0:
            msg = f"Filtering the VCF file in {self.file} with bcftools failed. Got return \
code {rc.returncode}. Command: \'{' '.join(command)}\'."
            logging.error(msg)
            logging.error("stout dump:")
            logging.error(rc.stdout)
            raise RuntimeError(msg)

        return rc.stdout.decode("utf-8")

    def exclude_indels(self, vcf: Union[None, pd.DataFrame]=None) -> pd.DataFrame:
        """Drop records whose REF or ALT allele is longer than one base.

        Records with a missing ALT allele (``.``) are kept, as they are
        single-base reference calls.

        Parameters
        ----------
        vcf : pandas.DataFrame or None, optional
            Records to filter. If None, filters the records stored in
            :attr:`vcf` in place. Defaults to None.

        Returns
        -------
        pandas.DataFrame
            Records with single-base REF and ALT alleles.
        """

        if vcf is None:
            inplace = True
            vcf = self.vcf
        else:
            inplace = False

        vcf = vcf[vcf.ref.str.len().eq(1) & vcf.alt.str.len().eq(1)]
        if inplace: self.vcf = vcf
        return vcf

    def add_info_columns(self, vcf: pd.DataFrame) -> pd.DataFrame:
        """Add allele depth, depth, and mapping quality columns to VCF records.

        Values are taken from the INFO column. Records with a missing ALT allele
        (``.``) are given the most common non-reference base as ALT allele.

        Parameters
        ----------
        vcf : pandas.DataFrame
            VCF records, as returned by :meth:`read`, with a Pilon-style ``BC``
            INFO tag (base counts of A, C, G and T).

        Returns
        -------
        pandas.DataFrame
            A copy of ``vcf`` with these extra columns (existing columns with the
            same name are kept):

            - ``base_counts``: the raw ``BC`` value (e.g. ``"0,12,0,30"``);
            - ``mapq``: mean mapping quality (``MQ``);
            - ``depth``: depth of coverage (``DP``);
            - ``p_alt``: the CleanSweep score (``CSP``), or ``NA`` if absent;
            - ``alt_bc`` and ``ref_bc``: base counts of the ALT and REF alleles.
        """

        # pandas calls the functions below once with an empty row when given an
        # empty table, which would raise misleading warnings. Skip that case.
        if vcf.empty:
            return vcf.assign(
                **{
                    col: None
                    for col in ["base_counts", "mapq", "depth", "p_alt", "alt_bc", "ref_bc"]
                    if not col in vcf
                }
            )

        if not hasattr(vcf, "base_counts"):
            vcf = vcf.assign(base_counts = vcf["info"] \
                .apply(partial(get_info_value, tag="BC", dtype=str)))

        if not hasattr(vcf, "mapq"):
            vcf = vcf.assign(mapq = vcf["info"] \
                .apply(partial(get_info_value, tag="MQ", dtype=int)))

        if not hasattr(vcf, "depth"):
            vcf = vcf.assign(depth = vcf["info"] \
                .apply(partial(get_info_value, tag="DP", dtype=int)))

        if not hasattr(vcf, "p_alt"):
            vcf = vcf.assign(p_alt = vcf["info"] \
                .apply(
                    lambda x: (
                        get_info_value(x, tag="CSP", dtype=float)
                        if "CSP=" in x and x != "."
                        else pd.NA
                    )
                )
            )

        # If a variant is missing alternate allele information, extract is from the base counts
        vcf.loc[
            vcf.alt.eq("."),
            "alt"
        ] = vcf[
            vcf.alt.eq(".")
        ].apply(
            lambda x: self.__alt_from_base_counts(
                x.base_counts,
                x.ref
            ),
            axis = 1
        )

        return vcf.assign(
            alt_bc = vcf.apply(
                lambda x: self.extract_base_counts(
                    x.base_counts,
                    x.alt
                ),
                axis = 1
            ),
            ref_bc = vcf.apply(
                lambda x: self.extract_base_counts(
                    x.base_counts,
                    x.ref
                ),
                axis = 1
            )
        )

    def extract_base_counts(
        self,
        base_counts: str,
        nucleotide: str,
    ) -> int:
        """Return the base count of one nucleotide from a Pilon ``BC`` value.

        Parameters
        ----------
        base_counts : str
            Comma-separated base counts of A, C, G and T (e.g. ``"0,12,0,30"``).
        nucleotide : str
            One of ``"A"``, ``"C"``, ``"G"`` or ``"T"``.

        Returns
        -------
        int
            Base count of ``nucleotide``. Zero, with a warning, for any other
            value (e.g. ``"N"``).
        """

        # Order of bases in the VCF BC tag
        bases = {"A": 0, "C": 1, "G": 2, "T": 3}

        if isinstance(nucleotide, str) and nucleotide in bases:
            return int(base_counts.split(",")[bases[nucleotide]])
        else:
            warn(f"Got unknown base {nucleotide}. Setting base count to 0.")
            return 0

    def __alt_from_base_counts(
        self,
        base_counts: str,
        ref: str
    ) -> str:
        """Return the non-reference base with the highest base count.

        Parameters
        ----------
        base_counts : str
            Comma-separated base counts of A, C, G and T.
        ref : str
            Reference base, which is never returned.

        Returns
        -------
        str
            The most common non-reference base. Ties go to the first base in
            A, C, G, T order.
        """

        # Order of bases in the VCF BC tag
        bases = ["A", "C", "G", "T"]

        # Convert base counts to int, setting the base count for the ref allele
        # to the lowest count
        bc = [
            int(x) if b != ref else -1
            for x, b in zip(
                base_counts.split(","),
                bases
            )
        ]

        # Find the maximum base count (alt allele)
        return bases[np.argmax(bc)]

def get_info_value(s:str, tag:str, delim:str = ";", dtype = float):
    """Extract the value of one tag from a VCF INFO string.

    Parameters
    ----------
    s : str
        INFO column of a record (e.g. ``"DP=30;MQ=60;BC=0,12,0,18"``).
    tag : str
        Name of the INFO tag (e.g. ``"DP"``).
    delim : str, optional
        Separator between INFO fields. Defaults to ``";"``.
    dtype : callable, optional
        Function converting the value from text (e.g. ``int``). Defaults to
        ``float``.

    Returns
    -------
    object or None
        The converted value, or None if the tag is absent or the conversion
        fails (e.g. for a missing value ``"."``).
    """

    if not tag in s: return None

    str_value = s.split(tag+"=")[-1].split(delim)[0]

    try:
        return dtype(str_value)
    except:
        return None

def _declared_ids(header: str) -> set:
    """Return the FILTER and INFO IDs declared in a VCF header.

    Parameters
    ----------
    header : str
        Raw VCF header.

    Returns
    -------
    set of tuple
        Pairs such as ``("INFO", "DP")`` or ``("FILTER", "LowCov")``.
    """
    return set(
        re.findall(r"^##(INFO|FILTER)=<ID=([^,>]+)", header, flags=re.MULTILINE)
    )

def format_vcf_header(
    header: str,
    chrom: Union[None, str, List] = None,
    ref: Union[None, File, str] = None,
    add_filters: bool = True
) -> str:
    """Update a VCF header for a VCF file written by CleanSweep.

    Sets the file format to VCFv4.2, the file date to today, and the source to
    CleanSweep, then adds the command line used to run CleanSweep and the
    descriptions of the FILTER and INFO fields that CleanSweep writes (see
    :data:`CLEANSWEEP_HEADER_LINES`). A description is only added if the input
    header does not already declare that ID, so no ID is declared twice.

    Parameters
    ----------
    header : str
        Header of the input VCF, as returned by :meth:`VCF.get_header` (ending
        with the ``#CHROM`` line and a newline).
    chrom : str, list of str or None, optional
        If given, adds a ``##CleanSweepChrom`` line listing these contigs.
        Defaults to None.
    ref : File, str or None, optional
        If given, adds a ``##CleanSweepReference`` line with this value.
        Defaults to None.
    add_filters : bool, optional
        If True, adds the CleanSweep FILTER and INFO descriptions. Defaults to
        True.

    Returns
    -------
    str
        The new header, ending with the ``#CHROM`` line (no trailing newline).
    """

    lines = []

    for line in header.split("\n"):

        if line.startswith("##fileformat="):
            # Update VCF version
            line = "##fileformat=VCFv4.2"

        elif line.startswith("##fileDate="):
            # Update date
            line = f"##fileDate={date.today().strftime('%Y%m%d')}"

        elif line.startswith("##source="):
            # Update source
            line = f"##source=\"CleanSweep version {__version__}\""

        elif line.startswith(("##INFO=<ID=MQ,", "##INFO=<ID=BQ,")):
            # Pilon declares these as Integer, but the VCF specification (and
            # bcftools) expects Float. Integer values are valid floats.
            line = line.replace("Type=Integer", "Type=Float")

        lines.append(line)

    # Add descriptors for CleanSweep fields not already declared in the header
    declared = _declared_ids(header)
    new_lines = [
        f"##CleanSweepCommand=\"{' '.join(sys.argv)}\""
    ] + (
        [
            line for line in CLEANSWEEP_HEADER_LINES
            if not _declared_ids(line) <= declared
        ]
        if add_filters
        else []
    )

    if not chrom is None:

        if isinstance(chrom, str): chrom = [chrom]
        new_lines.append(f"##CleanSweepChrom=\"{','.join(chrom)}\"")

    if not ref is None:
        new_lines.append(
            f"##CleanSweepReference=\"{str(ref)}\""
        )

    # The header ends with the #CHROM line followed by an empty string (from the
    # final newline). New lines go just before the #CHROM line.
    lines = lines[:-2] + new_lines + lines[-2:-1]

    return "\n".join(lines)

def _allele_depths(record: pd.Series) -> str:
    """Return the INFO/AD value of a record: its REF and ALT base counts.

    AD has one value per allele (``Number=R``), REF first, as in ``"12,30"``.
    CleanSweep only knows the base counts of REF and one ALT allele, so the
    value is missing (``"."``) if either count is missing or if the record
    does not have exactly one ALT allele.

    Parameters
    ----------
    record : pandas.Series
        A record with an ``alt`` value and, optionally, ``ref_bc`` and
        ``alt_bc`` values.

    Returns
    -------
    str
        The AD value.
    """
    counts = [record.get("ref_bc"), record.get("alt_bc")]
    one_alt_allele = record["alt"] != "." and "," not in record["alt"]

    if not one_alt_allele or any(pd.isna(count) for count in counts):
        return "."
    return ",".join(str(int(count)) for count in counts)

def write_vcf(
    vcf: pd.DataFrame,
    file: File,
    header: str,
    chrom: Union[None, str, List] = None,
):
    """Write CleanSweep results to a VCF file.

    For each record:

    - FILTER is the CleanSweep result (``cleansweep_filter`` column) or, where
      that is missing, the input FILTER value;
    - the genotype is ``1`` if the CleanSweep result is ``PASS`` and ``0``
      otherwise;
    - INFO gets four extra fields: ``PILON`` (the original FILTER value, with
      multiple flags separated by commas), ``CSP`` (the CleanSweep score,
      rounded to 3 decimal places), ``RD`` (REF base count) and ``AD`` (REF
      and ALT base counts, e.g. ``12,30``; ``.`` if unknown or if the record
      does not have exactly one ALT allele).

    Parameters
    ----------
    vcf : pandas.DataFrame
        Records to write, with the fixed VCF columns (``chrom`` to ``format``)
        and, optionally, ``cleansweep_filter``, ``pilon_filter``, ``p_alt``,
        ``ref_bc`` and ``alt_bc`` columns.
    file : File
        Output VCF file (plain text). Overwritten if it exists.
    header : str
        Header of the input VCF, updated with :func:`format_vcf_header`.
    chrom : str, list of str or None, optional
        Contigs passed to :func:`format_vcf_header`. Defaults to None.
    """

    header = format_vcf_header(
        header,
        chrom = chrom
    )

    if not "cleansweep_filter" in vcf.columns:
        vcf = vcf.assign(
            cleansweep_filter = pd.NA
        )

    # The original FILTER value, written to INFO/PILON. write_full_vcf changes the
    # FILTER of records not evaluated by CleanSweep, so it keeps the original value
    # in a pilon_filter column.
    if "pilon_filter" in vcf.columns:
        pilon_filter = vcf["pilon_filter"].where(vcf["pilon_filter"].notna(), vcf["filter"])
    else:
        pilon_filter = vcf["filter"]

    vcf = vcf.assign(
        # ";" separates INFO fields, so multiple FILTER flags (e.g. "Amb;LowCov")
        # must use another separator
        pilon_filter = pilon_filter.astype(str).str.replace(";", ",", regex=False)
    )

    # Subset the columns in the VCF spec (except the sample column, which is
    # replaced by the CleanSweep genotype) and add fields to INFO
    fmt_vcf = vcf[
        _VCF_HEADER[:-1]
    ].rename(
        columns = {
            k: k.upper()
            for k in _VCF_HEADER
        }
    ).drop(
        columns = "FILTER"
    ).assign(
        FILTER = vcf["filter"].where(
                vcf.cleansweep_filter.isna(),
                vcf.cleansweep_filter
            ),
        SAMPLE = vcf.cleansweep_filter \
            .eq("PASS") \
            .astype("Int8"),
        INFO = vcf.apply(
            lambda x: ";".join(
                [
                    x["info"],
                    "PILON=" + x["pilon_filter"],
                    "CSP=" + str(
                        round(x.p_alt, 3)
                        if (
                            "p_alt" in x and \
                            not pd.isna(x["p_alt"]) and \
                            not x["p_alt"] is None
                        ) else "."
                    ),
                    "RD=" + (
                        str(int(x.ref_bc))
                        if (
                            "ref_bc" in x and \
                            not pd.isna(x["ref_bc"]) and \
                            not x["ref_bc"] is None
                        ) else "."
                    ),
                    "AD=" + _allele_depths(x),
                ]
            ),
            axis = 1
        ) if len(vcf) else pd.Series(dtype=str)
    )[
        [
            x.upper()
            for x in _VCF_HEADER
        ]
    ]

    # Convert DataFrame to TSV lines
    records = [
        "\t".join(x.astype(str))
        for x in fmt_vcf.values
    ]

    # Write VCF, ending every line (including the last) with a newline
    with open(file, "w") as out:

        out.write(
            "\n".join(
                [header] + records
            ) + "\n"
        )

def write_full_vcf(
    vcf: pd.DataFrame,
    full_vcf: File,
    file: File,
    header: str,
    *,
    chrom: Union[None, str, List] = None,
    min_dp: int = 0
):
    """Write CleanSweep results together with every other site of the input VCF.

    Records evaluated by CleanSweep (in ``vcf``) are written with their
    CleanSweep result. All other single-base records of ``full_vcf`` are added
    with genotype ``0`` and a FILTER value of:

    - ``LowCov`` if their depth (``DP``) is below ``min_dp``;
    - ``FAIL`` if their FILTER was ``PASS`` or contained ``Amb``;
    - their original FILTER value otherwise.

    The original FILTER value of each record is kept in INFO/PILON.

    Parameters
    ----------
    vcf : pandas.DataFrame
        Records evaluated by CleanSweep, as returned by
        :meth:`cleansweep.filter.VCFFilter.fit`.
    full_vcf : File
        The input VCF of ``cleansweep filter`` (the Pilon VCF).
    file : File
        Output VCF file (plain text). Overwritten if it exists.
    header : str
        Header of the input VCF, updated with :func:`format_vcf_header`.
    chrom : str, list of str or None, optional
        Keep only records of ``full_vcf`` on these contigs. Defaults to None (all
        contigs).
    min_dp : int, optional
        Minimum depth of coverage. Defaults to 0.
    """

    # Read full VCF
    full = VCF(full_vcf).read(
        chrom = chrom,
        add_base_counts = False
    )

    # Get the sample name
    sample_name = full.columns.to_list()[-1]

    # Keep the original FILTER value for INFO/PILON
    full = full.assign(
        pilon_filter = full["filter"]
    )

    # Fail sites with depth < min DP
    full = full.assign(
        filter = full["filter"].where(
            full["info"].apply(
                lambda x: get_info_value(x, "DP", dtype=int)
            ).ge(min_dp),
            "LowCov"
        )
    )

    # Pass ambiguous sites not evaluated by CleanSweep
    full.loc[
        full["filter"].str.contains("Amb"),
        "filter"
    ] = "PASS"

    # Set genotype info in sites not evaluated to ref
    full = full.assign(
        **{sample_name: "0"}
    )

    # Fail sites not meeting the alt depth threshold for CleanSweep evaluation
    full.loc[
        full["filter"].eq("PASS") & \
        (
            ~full.chrom.isin(vcf.chrom) | \
            ~full.pos.isin(vcf.pos)
        ),
        "filter"
    ] = "FAIL"

    # Exclude positions in the VCF to write
    in_out_vcf = (
        full.chrom + "_" + full.pos.astype(str)
    ).isin(
        vcf.chrom + "_" + vcf.pos.astype(str)
    )

    vcf = pd.concat(
        [
            full[~in_out_vcf],
            vcf
        ]
    ).sort_values(["chrom", "pos"])

    # Write to output
    write_vcf(
        vcf = vcf,
        file = file,
        header = header,
        chrom = chrom
    )
