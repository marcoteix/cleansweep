"""The ``cleansweep prepare`` subcommand."""
import argparse
import logging
from pathlib import Path
from typing import List, Union
from cleansweep.cli.commands import Subcommand
from cleansweep.nucmer import NucmerAlignment
from cleansweep.typing import File, Directory
from cleansweep.io import StrainGSTParser

class PrepareCmd(Subcommand):
    """Prepares a reference for alignment by masking regions in background strains that align
    to the strain of interest.

    Aligns each background genome to the target genome with nucmer, removes the
    regions they share, and writes the target genome followed by the masked
    background genomes (cleansweep.reference.fa), plus a file used by
    cleansweep filter (cleansweep.prepare.swp).
    """

    def add_arguments(self, parser: argparse.ArgumentParser):
        """Add the ``cleansweep prepare`` options to a parser.

        Parameters
        ----------
        parser : argparse.ArgumentParser
            Parser of the ``prepare`` subcommand.
        """

        parser.add_argument("reference", type=str, help="Reference FASTA file (of the strain of interest) if \
--file is not provided or the name of the strain of interest if --file is otherwise set.")
        parser.add_argument("--background", "-b", type=str, nargs="*", help="Reference FASTAs for the background \
strains.", required=False)
        parser.add_argument("--output", "-o", type=str, required=True, help="Output directory.")
        parser.add_argument("--file", "-f", type=str, nargs="+", required=False, help="If provided, automatically \
finds the FASTA files for the query and background strains given a set of StrainGST report TSV files with the \
strains detected in this sample. If set, --database must also be specified. The 'reference' argument should be the \
name of the strain of interest, as it appears on the StrainGST output files.")
        parser.add_argument("--database", "-db", type=str, required=False, help="Path to a directory containing \
the StrainGST databases. The FASTA files for the detected strains must all be somewhere in this directory. \
CleanSweep will look for files with a name matching the pattern [strain].fa, with [strain] the name of the \
strains detected by StrainGST in this sample. Make sure there is only one file per strain matching this pattern \
in the directory. Ignored if --file is not provided.")
        parser.add_argument("--tmp", "-t", type=str, required=False, help="Writes temporary files to this \
directory. If not set, writes to a folder named tmp in the output directory.")
        parser.add_argument("--keep-tmp", "-k", action="store_true", help="If set, keeps temporary files.")
        parser.add_argument("--verbosity", "-V", type=int, choices = [0, 1, 2, 3, 4], help = "Logging verbosity. \
Ranges from 0 (errors) to 4 (debug). Defaults to %(default)s.", default=1)

        nucmer_grp = parser.add_argument_group("Alignment options")
        nucmer_grp.add_argument("--min-identity", "-mi", type=float, help="Masks alignments with at least this \
identity. Must be between 0 and 1. Default is %(default)f.", default=0.95)
        nucmer_grp.add_argument("--min-length", "-ml", type=int, help="Masks alignments of at least this length. \
Default is %(default)d.", default=150)


    def run(
        self,
        reference: Union[File, str],
        background: List[File],
        output: File,
        file: Union[List[File], None],
        database: Union[Directory, None],
        tmp: Union[None, Directory],
        keep_tmp: bool,
        min_identity: float,
        min_length: int,
        verbosity: int = 1,
        **kwargs
    ):
        """Run ``cleansweep prepare``.

        Writes ``cleansweep.reference.fa``, ``cleansweep.prepare.swp`` and
        ``cleansweep.prepare.log`` to the output folder (see
        :meth:`cleansweep.nucmer.NucmerAlignment.prepare`).

        Parameters
        ----------
        reference : File or str
            FASTA file of the target strain, or its StrainGST name if ``file``
            is given.
        background : list of File or None
            FASTA files of the background strains. Ignored if ``file`` is given.
        output : File
            Output folder. Its parent folder must exist.
        file : list of File or None
            StrainGST reports used to find the FASTA files (see
            :class:`cleansweep.io.StrainGSTParser`).
        database : Directory or None
            Folder with the StrainGST reference FASTA files. Required with
            ``file``.
        tmp : Directory or None
            Folder for temporary files. Defaults to ``<output>/tmp``.
        keep_tmp : bool
            If True, keeps the temporary files.
        min_identity : float
            Minimum alignment identity (0 to 1) for a region to count as shared.
        min_length : int
            Minimum alignment length for a region to count as shared.
        verbosity : int, optional
            Logging level, from 0 (errors only) to 4 (debug). Defaults to 1.

        Raises
        ------
        ValueError
            If ``file`` is given without ``database``.
        """

        outdir = Path(output)
        outdir.mkdir(parents=False, exist_ok=True)

        # Set up logging
        logging.basicConfig(
            filename = outdir.joinpath("cleansweep.prepare.log"),
            filemode = "w",
            encoding = "utf-8",
            level = (4-verbosity) * 10
        )

        # Check if a file was provided
        if not file is None:

            if database is None:
                raise ValueError("Provided a --file without setting a --database.")

            straingst_parser = StrainGSTParser()

            # Find FASTAs for each detected strain
            fastas = straingst_parser.get_references(
                query = str(reference),
                straingst_strains = file,
                database_dir = database
            )

            reference = fastas["query"]
            background = fastas["background"]


        nucmer = NucmerAlignment(
            min_identity = min_identity,
            min_length = min_length
        )

        nucmer.prepare(
            reference = reference,
            queries = background,
            output = output,
            tmp_dir = tmp,
            keep_tmp = keep_tmp
        )
