"""
``cleansweep align``: align plate sweep reads to the reference of ``cleansweep prepare``.

The reads are aligned with bwa mem, sorted with samtools, unmapped reads are dropped, and the
BAM file is indexed. bwa mem writes the MD tags that ``cleansweep filter`` needs.

The penalties are scaled by ``strictness`` (s): ``-B 4s -O 6s -E s -L 5s -U 9s``, with ``-a``
(every alignment is output; all but the primary one are flagged secondary, which CleanSweep
skips). The default s = 6 gives ``-B 24 -O 36 -E 6 -L 30 -U 54``. Competitive alignment
matters: reads from regions specific to a background strain must map to that strain's
contigs, and reads from shared regions must map to the target with the background alleles at
the marker sites.

The CleanSweep 2 estimator was validated on BAM files aligned with
``bwa mem -O 36 -E 36 -L 40 -U 54 -B 24`` (no ``-a``), then sorted, filtered with ``-F 4`` and
indexed; ``cleansweep align``'s defaults were kept as they were.
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import subprocess
import tempfile
from typing import Iterable, Union

import numpy as np

from cleansweep.typing import File


@dataclass
class BwaMem:
    """
    Align reads with bwa mem.

    Parameters
    ----------
    threads : int
        bwa threads. Defaults to 1.
    strictness : int
        Multiplier of the bwa mem penalties (see the module docstring). Defaults to 6.
    """

    threads: int = 1
    strictness: int = 6

    def __post_init__(self):

        if not isinstance(self.threads, int):
            raise ValueError(f"Threads should be an integer, got {type(self.threads)} "
                             f"({self.threads}).")
        if not isinstance(self.strictness, int):
            raise ValueError(f"Strictness should be an integer, got {type(self.strictness)} "
                             f"({self.strictness}).")
        if self.threads < 1:
            raise ValueError(f"Got a non-positive number of threads ({self.threads}).")
        if self.strictness < 1:
            raise ValueError(f"Strictness must be positive. Got {self.strictness}.")

    def bwa_command(self, reads: Iterable[File], reference: File) -> list:
        """
        The bwa mem command.

        Parameters
        ----------
        reads : iterable of str or Path
            One FASTQ (single-end or interleaved) or two (paired-end).
        reference : str or Path
            Indexed reference FASTA.

        Returns
        -------
        list of str
            The command.
        """
        s = self.strictness
        return ["bwa", "mem",
                "-B", str(4 * s), "-O", str(6 * s), "-E", str(s), "-L", str(5 * s),
                "-U", str(9 * s), "-t", str(self.threads), "-a",
                str(reference), *[str(x) for x in reads]]

    def align(self, reads: Iterable[File], reference: File, output: File) -> None:
        """
        Index the reference, align the reads, and write a sorted, indexed BAM file of the
        mapped reads.

        Parameters
        ----------
        reads : iterable of str or Path
            One or two FASTQ files.
        reference : str or Path
            Reference FASTA (``cleansweep.reference.fa``). It is indexed with ``bwa index``.
        output : str or Path
            Output BAM file. Its directory must exist.

        Raises
        ------
        FileNotFoundError
            If an input or the output directory does not exist.
        RuntimeError
            If bwa or samtools fails. Every process of the pipe ``bwa mem | samtools sort |
            samtools view`` is waited for and its exit status checked.
        """
        reads = list(reads)
        self.__check_file_exists(reads)
        self.__check_file_exists(reference)
        self.__check_file_exists(Path(output).parent)

        _run(["bwa", "index", str(reference)])

        bwa_command = self.bwa_command(reads, reference)
        sort_command = ["samtools", "sort"]
        view_command = ["samtools", "view", "-F", "4", "-o", str(output)]
        logging.info(" | ".join(" ".join(command) for command in
                                [bwa_command, sort_command, view_command]))

        # The messages of each process go to a temporary file: a pipe that nobody reads
        # would block the process once its buffer is full
        with tempfile.TemporaryFile() as bwa_err, tempfile.TemporaryFile() as sort_err, \
                tempfile.TemporaryFile() as view_err:
            bwa = subprocess.Popen(bwa_command, stdout=subprocess.PIPE, stderr=bwa_err)
            sort = subprocess.Popen(sort_command, stdin=bwa.stdout, stdout=subprocess.PIPE,
                                    stderr=sort_err)
            # Close the parent's copies of the pipes, so a process gets a broken pipe if the
            # next one exits early, instead of hanging
            bwa.stdout.close()
            view = subprocess.Popen(view_command, stdin=sort.stdout, stderr=view_err)
            sort.stdout.close()

            # Wait for every process, last first
            statuses = [(view_command, view.wait(), view_err),
                        (sort_command, sort.wait(), sort_err),
                        (bwa_command, bwa.wait(), bwa_err)]

            for command, status, err in reversed(statuses):
                if status != 0:
                    err.seek(0)
                    message = err.read().decode(errors="replace")[-5000:]
                    raise RuntimeError(f"Command \"{' '.join(command)}\" failed with return "
                                       f"code {status}:\n{message}")

        _run(["samtools", "index", str(output)])

    def get_error_rate(self) -> float:
        """Approximate per-base mismatch rate implied by the mismatch penalty."""
        return .75 * np.exp(-1 * np.log(4) * int(4 * self.strictness))

    def __check_file_exists(self, file: Union[Iterable[File], File]):

        if isinstance(file, (str, Path)):
            file = [file]
        for f in file:
            if not Path(f).exists():
                raise FileNotFoundError(f"File {str(f)} does not exist.")


def _run(command: list) -> subprocess.CompletedProcess:
    """Run a command, raising an error with its messages if it fails."""
    logging.debug(f"Running \"{' '.join(command)}\"...")
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command \"{' '.join(command)}\" failed with return code "
                           f"{result.returncode}:\n{result.stderr}")
    return result
