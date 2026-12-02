"""Selection of the candidate variants evaluated by ``cleansweep filter``."""
import subprocess
from dataclasses import dataclass
from cleansweep.typing import File
from cleansweep.vcf import VCF
import pandas as pd
import logging

@dataclass
class AugmentVariantCalls:
    """Selects candidate variants from a Pilon VCF.

    Pilon only calls a variant when the alternate allele is the majority allele
    at a site. In a plate sweep, an allele of the target strain can be a minority
    allele, so CleanSweep also evaluates sites where Pilon did not call a
    variant but where a non-reference base has enough reads.
    """

    def augment(
        self,
        vcf: File,
        query: str,
        min_alt_bc: int,
        output: File
    ) -> pd.DataFrame:
        """Write and read the candidate variants of one contig.

        A site is a candidate if either:

        - a non-reference base has more than ``min_alt_bc`` reads (Pilon ``BC``
          INFO tag), or
        - Pilon called a variant there (``INFO/AC > 0``) with FILTER ``PASS``.

        Parameters
        ----------
        vcf : File
            Pilon VCF file, bgzip-compressed and indexed.
        query : str
            Contig of the target strain to read.
        min_alt_bc : int
            Minimum number of reads supporting a non-reference base.
        output : File
            Path where the candidate sites are written as a VCF file.

        Returns
        -------
        pandas.DataFrame
            The candidate sites (single-base variants only), as returned by
            :meth:`cleansweep.vcf.VCF.read`, with allele depth columns. Empty if
            there are no candidate sites.

        Raises
        ------
        RuntimeError
            If bcftools fails.
        """

        filter_expression = f"(INFO/BC[0] > {min_alt_bc} & REF != \"A\") | \
(INFO/BC[1] > {min_alt_bc} & REF != \"C\") | \
(INFO/BC[2] > {min_alt_bc} & REF != \"G\") | \
(INFO/BC[3] > {min_alt_bc} & REF != \"T\") | \
(INFO/AC > 0 & FILTER=\"PASS\")"

        cmd = [
            "bcftools",
            "view",
            "-i",
            filter_expression,
            "-r",
            str(query),
            str(vcf)
        ]

        logging.info(
            f"Augmenting variant calls (alt base count > {min_alt_bc}) with the command \"{' '.join(cmd)}\"..."
        )

        with open(output, "w") as file:
            rc = subprocess.run(
                cmd,
                stdout = file
            )

        logging.debug(
            f"Got return code {rc.returncode} (stdout: {rc.stdout})."
        )

        if rc.returncode:
            raise RuntimeError(
                f"Failed to augment the variant calls for file {str(vcf)} with the \
command \"{' '.join(cmd)}\". Got the following error: {rc.stdout}."
            )

        # Read augmented VCF
        try:
            vcf_df = VCF(output).read(
                chrom = query,
            )
            logging.debug(
                f"The augmented VCF has {len(vcf_df)} variants."
            )
        except pd.errors.EmptyDataError:
            raise RuntimeError(
                f"The augmented VCF file in {str(output)} is empty or has no SNVs."
            )

        return vcf_df
