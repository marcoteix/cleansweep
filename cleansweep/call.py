"""
``cleansweep call``: prepare → align → filter in one command.

The steps reuse the classes of the subcommands (:class:`cleansweep.nucmer.NucmerAlignment`,
:class:`cleansweep.align.BwaMem` and :class:`cleansweep.filter.CleanSweepFilter`). Each step
writes to its own subfolder of the output directory, with its own log:

.. code-block:: text

    OUTPUT/
        prepare/   cleansweep.reference.fa, cleansweep.prepare.swp, cleansweep.prepare.log
        align/     cleansweep.alignment.bam (+ .bai), cleansweep.align.log
        filter/    cleansweep.variants.vcf.gz (+ .tbi), cleansweep.filter.csp,
                   cleansweep.filter.log

A failed step stops the run with that step's error.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List, Optional, Sequence

from cleansweep.align import BwaMem
from cleansweep.filter import LOG_NAME as FILTER_LOG_NAME
from cleansweep.filter import CleanSweepFilter, FilterParameters
from cleansweep.io import StrainGSTParser
from cleansweep.logs import log_to_file
from cleansweep.nucmer import NucmerAlignment
from cleansweep.summary import FilterSummary
from cleansweep.typing import Directory, File

#: Name of the BAM file written by the align step.
ALIGNMENT_NAME = "cleansweep.alignment.bam"


@dataclass
class CallResult:
    """
    The outputs of :meth:`CleanSweepCall.run`.

    Attributes
    ----------
    prepare_dir, align_dir, filter_dir : Path
        The step folders.
    bam : Path
        The aligned reads.
    vcf : Path
        The output VCF.
    summary : FilterSummary
        The filter's summary.
    """

    prepare_dir: Path
    align_dir: Path
    filter_dir: Path
    bam: Path
    vcf: Path
    summary: FilterSummary


@dataclass
class CleanSweepCall:
    """
    Run prepare, align and filter.

    Parameters
    ----------
    min_identity : float
        Prepare: see :class:`cleansweep.nucmer.NucmerAlignment`. Defaults to 0.95.
    min_length : int
        Prepare: see :class:`cleansweep.nucmer.NucmerAlignment`. Defaults to 150.
    strictness : int
        Align: see :class:`cleansweep.align.BwaMem`. Defaults to 6.
    filter_parameters : FilterParameters, optional
        Filter parameters (including the threads, also used by bwa). Defaults to the defaults.
    """

    min_identity: float = 0.95
    min_length: int = 150
    strictness: int = 6
    filter_parameters: Optional[FilterParameters] = None

    def run(
        self,
        reference: str,
        reads: Sequence[File],
        output: Directory,
        background: Optional[List[File]] = None,
        straingst_files: Optional[List[File]] = None,
        database: Optional[Directory] = None,
        sample_name: Optional[str] = None,
        variants_only: bool = False,
        tmp_dir: Optional[Directory] = None,
        keep_tmp: bool = False,
        verbosity: int = 1,
        progress: bool = False,
        command: Optional[str] = None,
    ) -> CallResult:
        """
        Run the three steps.

        Parameters
        ----------
        reference : str
            The target strain's FASTA, or its StrainGST name with ``straingst_files`` and
            ``database``.
        reads : sequence of str or Path
            One or two FASTQ files.
        output : str or Path
            Output directory.
        background : list of str or Path, optional
            Background strains' FASTAs (ignored with ``straingst_files``).
        straingst_files : list of str or Path, optional
            StrainGST result files listing the strains of the sample. The target is
            ``reference``; every other strain is a background.
        database : str or Path, optional
            StrainGST database folder (needed with ``straingst_files``).
        sample_name : str, optional
            Sample name. Defaults to the name of the output directory.
        variants_only : bool
            Filter: write only the candidate sites. Defaults to False.
        tmp_dir : str or Path, optional
            Parent of the steps' temporary folders. Defaults to each step's own default.
        keep_tmp : bool
            Keep the temporary files. Defaults to False.
        verbosity : int
            Log verbosity, 0 (errors) to 4 (debug). Defaults to 1.
        progress : bool
            Show progress bars. Defaults to False.
        command : str, optional
            Command line, for the outputs.

        Returns
        -------
        CallResult
            The outputs.

        Raises
        ------
        ValueError
            If the inputs are inconsistent (e.g., more than two read files).
        """
        reads = [Path(read) for read in reads]
        if not 1 <= len(reads) <= 2:
            raise ValueError(f"Give one or two read files, got {len(reads)}.")
        parameters = self.filter_parameters or FilterParameters()
        outdir = Path(output)
        prepare_dir, align_dir, filter_dir = (outdir.joinpath(name)
                                              for name in ("prepare", "align", "filter"))
        for folder in (prepare_dir, align_dir, filter_dir):
            folder.mkdir(parents=True, exist_ok=True)
        tmp_root = None if tmp_dir is None else Path(tmp_dir)
        sample_name = sample_name or outdir.resolve().name

        # --- Prepare ---
        with log_to_file(prepare_dir.joinpath("cleansweep.prepare.log"), verbosity):
            if straingst_files:
                if database is None:
                    raise ValueError("StrainGST files were given without a --database.")
                fastas = StrainGSTParser().get_references(
                    query=str(reference), straingst_strains=straingst_files,
                    database_dir=database)
                reference, background = fastas["query"], fastas["background"]
            logging.info(f"Preparing the reference of {reference} with backgrounds "
                         f"{background}...")
            NucmerAlignment(min_identity=self.min_identity, min_length=self.min_length).prepare(
                reference=reference, queries=background, output=prepare_dir,
                tmp_dir=None if tmp_root is None else tmp_root.joinpath("prepare"),
                keep_tmp=keep_tmp)
        alignment_reference = prepare_dir.joinpath("cleansweep.reference.fa")
        prepare_file = prepare_dir.joinpath("cleansweep.prepare.swp")

        # --- Align ---
        bam = align_dir.joinpath(ALIGNMENT_NAME)
        with log_to_file(align_dir.joinpath("cleansweep.align.log"), verbosity):
            BwaMem(threads=parameters.threads, strictness=self.strictness).align(
                reads=reads, reference=alignment_reference, output=bam)

        # --- Filter ---
        with log_to_file(filter_dir.joinpath(FILTER_LOG_NAME), verbosity):
            summary = CleanSweepFilter(parameters).run(
                bam=bam, prepare=prepare_file, output=filter_dir,
                reference=alignment_reference, sample_name=sample_name,
                variants_only=variants_only,
                tmp_dir=None if tmp_root is None else tmp_root.joinpath("filter"),
                keep_tmp=keep_tmp, progress=progress, command=command)

        return CallResult(prepare_dir=prepare_dir, align_dir=align_dir, filter_dir=filter_dir,
                          bam=bam, vcf=filter_dir.joinpath("cleansweep.variants.vcf.gz"),
                          summary=summary)
