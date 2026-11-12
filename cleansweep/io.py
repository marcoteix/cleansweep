"""Finding the reference FASTAs of the strains of a sample from StrainGST results."""

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import List, Union

import pandas as pd

from cleansweep.typing import Directory, File

FilePath = Union[str, Path]


@dataclass
class StrainGSTParser:
    """Find the FASTA of each strain detected by StrainGST in a sample."""

    def get_references(
        self,
        query: str,
        straingst_strains: List[File],
        database_dir: Directory
    ) -> dict:
        """
        The FASTAs of the target strain and of the background strains of a sample.

        Parameters
        ----------
        query : str
            Name of the target strain, as in the StrainGST results.
        straingst_strains : list of str or Path
            StrainGST result files (TSV, with a ``strain`` column) of the sample.
        database_dir : str or Path
            Folder with the strains' FASTAs (``[strain].fa``, searched recursively).

        Returns
        -------
        dict
            ``"query"``: the target's FASTA; ``"background"``: the FASTAs of every other
            detected strain.

        Raises
        ------
        ValueError
            If the target is not among the detected strains.
        RuntimeError
            If a strain has no FASTA, or several.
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
        """
        The FASTA of a strain: the one file matching ``**/*[strain].fa`` in the database.

        Parameters
        ----------
        strain : str
            Strain name.
        database_dir : str or Path
            Database folder.

        Returns
        -------
        str
            Path to the FASTA.

        Raises
        ------
        RuntimeError
            If no file, or several, match.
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
                f"Could not find a reference FASTA for strain {strain} in {str(database_dir)}. Gob pattern: \"**/*{strain}.fa\""
            )

        return str(results[0])
        