"""The ``cleansweep align`` subcommand."""
import argparse
from cleansweep.cli.commands import Subcommand
from cleansweep.typing import File
from cleansweep.align import BwaMem
from typing import List

class AlignCommand(Subcommand):
    """Aligns plate sweep reads to a reference with BWA MEM.

    Writes a sorted and indexed BAM file without unmapped reads.
    """

    def add_arguments(self, parser: argparse.ArgumentParser):
        """Add the ``cleansweep align`` options to a parser.

        Parameters
        ----------
        parser : argparse.ArgumentParser
            Parser of the ``align`` subcommand.
        """

        parser.add_argument(
            "reads", type=str, nargs="+",
            help = "Plate sweep reads FASTQ file(s)."
        )
        parser.add_argument(
            "--reference", "-r", type=str, required=True,
            help = "Reference FASTA from CleanSweep prepare."
        )
        parser.add_argument(
            "--output", "-o", type=str, default="alignment.bam",
            help = "Output file name. Defaults to %(default)s."
        )

        aln_grp = parser.add_argument_group("Alignment options")
        aln_grp.add_argument(
            "--strictness", "-s", type=int, default=6,
            help = "Controls how strict the alignment is. The BWA MEM extend, open, \
clip, mismatch, and unpaired penalties will be multiplied by this value. Default \
is %(default)d."
        )
        aln_grp.add_argument(
            "--threads", "-t", type=int, default=1,
            help="Number of threads. Default is %(default)d."
        )

    def run(
        self,
        reads: List[File],
        reference: File,
        output: File = "alignment.bam",
        strictness: int = 6,
        threads: int = 1,
        **kwargs
    ):
        """Run ``cleansweep align``.

        Parameters
        ----------
        reads : list of File
            FASTQ files (one for single-end reads, two for paired-end reads).
        reference : File
            Reference FASTA file from ``cleansweep prepare``.
        output : File, optional
            Output BAM file. Defaults to ``alignment.bam``.
        strictness : int, optional
            Factor applied to the BWA MEM penalties (see
            :class:`cleansweep.align.BwaMem`). Defaults to 6.
        threads : int, optional
            Number of BWA MEM threads. Defaults to 1.
        """

        bwa_mem = BwaMem(
            threads = threads,
            strictness = strictness
        )

        bwa_mem.align(
            reads = reads,
            reference = reference,
            output = output
        )
