"""Helpers to find the reference FASTA files of strains detected by StrainGST."""
from cleansweep.typing import File, Directory
from dataclasses import dataclass
from typing import List
from pathlib import Path
import pandas as pd
import logging

@dataclass
class StrainGSTParser:
    """Finds reference FASTA files for the strains detected by StrainGST.

    Used by ``cleansweep prepare --file``: instead of listing the target and
    background FASTA files by hand, the user gives the StrainGST reports of a
    sample and a folder with the StrainGST reference database, and this class
    finds one FASTA file per detected strain.
    """

    def get_references(
        self,
        query: str,
        straingst_strains: List[File],
        database_dir: Directory
    ) -> dict:
        """Find the FASTA files of the target strain and of the background strains.

        Parameters
        ----------
        query : str
            Name of the target strain, exactly as it appears in the ``strain``
            column of the StrainGST reports.
        straingst_strains : list of File
            StrainGST strain reports (TSV files with a ``strain`` column). All
            reports are concatenated, so strains detected in any of them are
            used.
        database_dir : Directory
            Folder searched (recursively) for the FASTA files, see
            :meth:`find_fasta`.

        Returns
        -------
        dict
            A dictionary with two keys: ``"query"``, the path to the FASTA file
            of the target strain, and ``"background"``, a list of paths to the
            FASTA files of all other detected strains.

        Raises
        ------
        ValueError
            If the target strain is not among the detected strains.
        RuntimeError
            If zero or several FASTA files match a detected strain.
        """

        # Read StrainGST output files and concatenate
        logging.debug(
            f"Reading the StrainGST output files in {', '.join([str(x) for x in straingst_strains])}..."
        )

        straingst = pd.concat(
            [
                pd.read_table(
                    x,
                    index_col = 0
                )
                for x in straingst_strains
            ]
        )

        logging.debug(
            f"Found {len(straingst)} strains in the StrainGST output files."
        )

        # Make sure the query is one of the detected strains
        if not query in straingst.strain.values:
            raise ValueError(
                f"The query strain ({query}) is not one of the strains detected by StrainGST."
            )

        if len(straingst) == 1:
            logging.warning(
                "StrainGST only detected one strain in the sample. CleanSweep may behave unexpectedly."
            )

        # Find the FASTA for each strain
        straingst = straingst.assign(
            fasta = straingst.strain \
                .apply(
                    lambda x: self.find_fasta(
                        strain = x,
                        database_dir = database_dir
                    )
                )
        )

        return {
            "query": straingst.loc[
                    straingst.strain.eq(query),
                    "fasta"
                ].iloc[0],
            "background": straingst.loc[
                    straingst.strain.ne(query),
                    "fasta"
                ].to_list()
        }

    def find_fasta(
        self,
        strain: str,
        database_dir: Directory
    ) -> str:
        """Find the FASTA file of one strain in a database folder.

        Searches ``database_dir`` and all its subfolders for files matching the
        pattern ``*<strain>.fa``.

        Parameters
        ----------
        strain : str
            Name of the strain, as reported by StrainGST.
        database_dir : Directory
            Folder with the reference FASTA files.

        Returns
        -------
        str
            Path to the FASTA file of the strain.

        Raises
        ------
        RuntimeError
            If no file or more than one file matches the pattern.
        """

        database_dir = Path(database_dir)

        results = list(
            database_dir.glob(
                f"**/*{strain}.fa"
            )
        )

        if len(results) > 1:
            raise RuntimeError(
                f"Found multiple reference FASTA files for strain {strain}: {', '.join([str(x) for x in results])}."
            )
        elif not len(results):
            raise RuntimeError(
                f"Could not find a reference FASTA for strain {strain} in {str(database_dir)}. Glob pattern: \"**/*{strain}.fa\""
            )

        return str(results[0])
