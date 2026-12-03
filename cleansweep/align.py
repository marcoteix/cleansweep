"""Alignment of plate sweep reads with BWA MEM (``cleansweep align``)."""
from dataclasses import dataclass
from cleansweep.typing import File
from typing import Union, Iterable
import subprocess
from pathlib import Path
import logging

@dataclass
class BwaMem:
    """Aligns reads to the CleanSweep reference with BWA MEM.

    The alignment is made strict by multiplying the BWA MEM penalties by
    ``strictness``: mismatch (``-B``, 4 by default in BWA), gap open (``-O``,
    6), gap extension (``-E``, 1), clipping (``-L``, 5) and unpaired read pair
    (``-U``, 9). Strict alignment keeps reads from background strains from
    aligning to the target genome. All alignments of each read are reported
    (``-a``) and unmapped reads are removed.

    Parameters
    ----------
    threads : int, optional
        Number of BWA MEM threads. Defaults to 1.
    strictness : int, optional
        Factor applied to the BWA MEM penalties. Must be a positive integer.
        Defaults to 6.

    Raises
    ------
    ValueError
        If ``threads`` or ``strictness`` is not a positive integer.
    """

    threads: int = 1
    strictness: int = 6

    def __post_init__(self):

        if not isinstance(self.threads, int):
            raise ValueError(f"Threads should be an integer, got {type(self.threads)} ({self.threads}).")

        if not isinstance(self.strictness, int):
            raise ValueError(f"Strictness should be an integer, got {type(self.strictness)} ({self.strictness}).")

        if self.threads < 1:
            raise ValueError(f"Got a non-positive number of threads ({self.threads}).")

        if self.strictness < 1:
            raise ValueError(f"Strictness must be positive. Got {self.strictness}.")

    def align(
        self,
        reads: Iterable[File],
        reference: File,
        output: File
    ):
        """Align reads to a reference and write a sorted, indexed BAM file.

        Indexes the reference with ``bwa index``, aligns the reads with
        ``bwa mem``, sorts the alignments with ``samtools sort``, removes
        unmapped reads with ``samtools view -F 4``, and indexes the BAM file with
        ``samtools index``.

        Parameters
        ----------
        reads : iterable of File
            FASTQ files: one file for single-end reads, or two files for
            paired-end reads.
        reference : File
            Reference FASTA file (``cleansweep.reference.fa``). BWA index files
            are written next to it.
        output : File
            Output BAM file. Its folder must exist.

        Raises
        ------
        FileNotFoundError
            If an input file or the output folder does not exist.
        RuntimeError
            If any of the commands fails.
        """

        self.__check_file_exists(reads)
        self.__check_file_exists(reference)

        # Check that the output directory exists
        self.__check_file_exists(
            Path(output).parent
        )

        # Index fasta
        bwa_index_command = [
            "bwa", "index",
            str(reference)
        ]

        bwa_index_rc = subprocess.run(bwa_index_command)

        if bwa_index_rc.returncode != 0:
            msg = f"Indexing {str(reference)} with BWA failed. Got return code {bwa_index_rc.returncode}. Command: \'{' '.join(bwa_index_command)}\'."
            logging.error(msg)
            raise RuntimeError(msg)

        bwa_command = ["bwa", "mem"] + [
            "-B", str(int(4 * self.strictness)),
            "-O", str(int(6 * self.strictness)),
            "-E", str(int(self.strictness)),
            "-L", str(int(5 * self.strictness)),
            "-U", str(int(9 * self.strictness)),
            "-t", str(self.threads),
            "-a"
        ] + [
            str(reference)
        ] + [
            str(x) for x in reads
        ]

        print(" ".join(bwa_command))

        # Sort output
        sort_command = ["samtools", "sort"]

        # Remove unmapped reads and write the output BAM file
        view_command = [
            "samtools",
            "view",
            "-F", "4",
            "-o", str(output)
        ]

        # Run bwa mem | samtools sort | samtools view
        bwa = subprocess.Popen(
            bwa_command,
            stdout = subprocess.PIPE
        )

        sort = subprocess.Popen(
            sort_command,
            stdin = bwa.stdout,
            stdout = subprocess.PIPE
        )
        # Let bwa receive SIGPIPE if samtools sort exits early
        bwa.stdout.close()

        view = subprocess.Popen(
            view_command,
            stdin = sort.stdout,
            stderr = subprocess.PIPE
        )
        sort.stdout.close()

        _, view_errors = view.communicate()
        bwa.wait()
        sort.wait()

        # Check every step, in pipeline order, so the first failure is reported
        for command, process in [
            (bwa_command, bwa),
            (sort_command, sort),
            (view_command, view)
        ]:
            if process.returncode != 0:
                msg = f"Command \"{' '.join(command)}\" failed with return code {process.returncode}."
                if process is view and view_errors:
                    msg += f" Error: {view_errors.decode(errors='replace')}"
                logging.error(msg)
                raise RuntimeError(msg)

        if view_errors:
            logging.warning(
                f"samtools view reported: {view_errors.decode(errors='replace')}"
            )

        # Index BAM
        index_command = [
            "samtools",
            "index",
            str(output)
        ]

        index_rc = subprocess.run(index_command)

        if index_rc.returncode != 0:
            msg = f"Indexing {str(output)} with samtools failed. Got return code {index_rc.returncode}. Command: \'{' '.join(index_command)}\'."
            logging.error(msg)
            raise RuntimeError(msg)

    def __check_file_exists(
        self,
        file: Union[Iterable[File], File]
    ):
        """Check that one or more paths exist.

        Parameters
        ----------
        file : File or iterable of File
            Path(s) to check.

        Raises
        ------
        FileNotFoundError
            If a path does not exist.
        """

        if isinstance(file, (str, Path)):
            file = [file]

        for f in file:
            if not Path(f).exists():

                raise FileNotFoundError(
                    f"File {str(f)} does not exist."
                )
