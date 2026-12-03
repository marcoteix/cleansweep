"""The ``cleansweep filter`` subcommand."""
import argparse
from pathlib import Path
from typing import Literal, Union
import joblib
from cleansweep.cli.commands import Subcommand
from cleansweep.vcf import write_vcf, write_full_vcf, VCF
from cleansweep.filter import VCFFilter
from cleansweep.typing import File, Directory
import logging

def overdispersion_limit(value: str) -> float:
    """Parse and check the value of ``--max-overdispersion``.

    Parameters
    ----------
    value : str
        Value given on the command line.

    Returns
    -------
    float
        The value, if it is between 0.5 and 1.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not a number between 0.5 and 1.
    """
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: '{value}'")

    if not 0.5 <= number <= 1:
        raise argparse.ArgumentTypeError(f"must be between 0.5 and 1, got {value}")

    return number

class FilterCmd(Subcommand):
    """Filters the variants of a target strain, called by Pilon from plate sweep data.

    Reads a Pilon VCF file and flags false positive variants caused by reads
    from other (background) strains. Writes a VCF file in which the variants of
    the target strain have PASS in the FILTER column.
    """

    def add_arguments(self, parser: argparse.ArgumentParser):
        """Add the ``cleansweep filter`` options to a parser.

        Parameters
        ----------
        parser : argparse.ArgumentParser
            Parser of the ``filter`` subcommand.
        """

        io_grp = parser.add_argument_group(
            "Input/Output",
            "Input and output options."
        )

        io_grp.add_argument("input", type=str, help="Input Pilon VCF file.")
        io_grp.add_argument("prepare", type=str, help="Output .swp file from CleanSweep prepare \
(cleansweep.prepare.swp).")
        io_grp.add_argument("output", type=str, help="Output directory.")
        io_grp.add_argument("--variants", action="store_true", help="If set, only writes sites evaluated by \
CleanSweep, ignoring sites with no evidence of an alternate allele. Writes all sites by default.")
        io_grp.add_argument("--verbosity", "-V", type=int, choices = [0, 1, 2, 3, 4], help = "Logging verbosity. \
Ranges from 0 (errors) to 4 (debug). Defaults to %(default)s.", default=1)

        params_grp = parser.add_argument_group(
            "Filtering options",
            "Parameters and options for the CleanSweep filter."
        )

        params_grp.add_argument("--method", "-m", type=str, default="mixture",
            choices=["fast", "mixture"], help="Method used to fit the CleanSweep filters. If \"fast\", "
            "uses the maximum likelihood estimators based on the unique regions of the target strain "
            "for the distribution of depth of coverage. If \"mixture\", uses MCMC sampling to estimate "
            "these parameters, based on candidate variants in the VCF file. Defaults to %(default)s.")
        params_grp.add_argument("--min-depth", "-dp", type=int, default=5, help="Minimum depth of coverage \
for a site to be considered when filtering SNPs. SNPs at sites with fewer than this number of reads \
in pileups are automatically excluded and these sites are also ignored when estimating the depth of \
coverage for the query strain.")
        params_grp.add_argument("--min-alt-bc", "-a", type=int, default=10, help="Minimum alternate \
allele base count for a variant to pass the CleanSweep filters. The default is 10.")
        params_grp.add_argument("--min-ref-bc", "-r", type=int, default=10, help="Variants with fewer than \
this number of reference allele base counts pass the CleanSweep filters automatically.")
        params_grp.add_argument("--downsample", "-d", type=float, default=500, help="Number of candidate \
variants used to fit the mixture model. Values up to 1 are a fraction of the candidate variants. Only used \
with --method mixture. Defaults to %(default)s.")
        params_grp.add_argument("--max-overdispersion", "-v", type=overdispersion_limit, default=0.7, help="Limits \
the overdispersion of the depth of coverage of the query strain in the mixture model. The overdispersion, on a \
0 to 1 scale, is kept between 1 - VALUE and VALUE, so values closer to 1 allow a wider range. Must be between \
0.5 and 1. Only used with --method mixture. Defaults to %(default)s.")
        params_grp.add_argument("--overdispersion-bias", "-ob", type=float, help="Controls the overdispersion \
prior for the query strain. More specifically, it is the value of the alpha and beta parameters of a Beta \
distribution: greater values lead to an overdispersion closer to 0.5. Defaults to %(default)s.", default=1)
        params_grp.add_argument("--n-coverage-sites", "-Nc", type=int, help="Number of sites used to estimate the \
query depth of coverage. Defaults to %(default)s.", default=100000)
        params_grp.add_argument("--seed", "-s", type=int, default=23, help="Random seed.")

        mcmc_grp = parser.add_argument_group(
            "MCMC options",
            "Options for MCMC estimation."
        )

        mcmc_grp.add_argument("--n-chains", "-nc", type=int, default=5, help="Number of MCMC chains. \
Defaults to 5.")
        mcmc_grp.add_argument("--n-draws", "-nd", type=int, default=10000, help="Number of MCMC sampling \
iterations. Defaults to 10000.")
        mcmc_grp.add_argument("--n-burnin", "-nb", type=int, default=1000, help="Number of burn-in MCMC \
sampling iterations. Defaults to 1000.")
        mcmc_grp.add_argument("--threads", "-t", type=int, default=1, help="Number of threads used in \
MCMC. Defaults to 1.")
        mcmc_grp.add_argument("--engine", "-e", type=str, default="pymc", choices=["pymc", "numpyro", "nutpie"],
help="pyMC backend used for NUTS sampling. Default is \"pymc\".")

    def run(
        self,
        input: File,
        prepare: File,
        n_coverage_sites: int,
        min_depth: int,
        min_alt_bc: int,
        min_ref_bc: int,
        max_overdispersion: float,
        downsample: Union[int, float],
        seed: int,
        n_chains: int,
        n_draws: int,
        n_burnin: int,
        threads: int,
        engine: str,
        verbosity: int,
        output: Directory,
        overdispersion_bias: int,
        variants: bool,
        method: Literal["fast", "mixture"],
        **kwargs
    ):
        """Run ``cleansweep filter``.

        Filters the first contig of the target strain (as listed in the prepare
        file) and writes to the output folder:

        - ``cleansweep.variants.vcf``: the filtered variants
          (:func:`cleansweep.vcf.write_vcf` with ``--variants``, otherwise all
          sites with :func:`cleansweep.vcf.write_full_vcf`);
        - ``cleansweep.filter.swp``: the fitted :class:`cleansweep.filter.VCFFilter`;
        - ``cleansweep.posterior.swp``: the MCMC samples (``mixture`` method only);
        - ``cleansweep.filter.log``: the log file.

        Parameters
        ----------
        input : File
            Pilon VCF file, bgzip-compressed and indexed.
        prepare : File
            ``cleansweep.prepare.swp`` file from ``cleansweep prepare``.
        output : Directory
            Output folder. Its parent folder must exist.
        **kwargs
            The other options of :meth:`add_arguments`, passed on to
            :meth:`cleansweep.filter.VCFFilter.fit`.
        """

        outdir = Path(output)
        outdir.mkdir(parents=False, exist_ok=True)

        # Set up logging
        logging.basicConfig(
            filename = outdir.joinpath("cleansweep.filter.log"),
            filemode = "w",
            encoding = "utf-8",
            level = (4-verbosity) * 10
        )

        # Set a temporary directory
        tmp_dir = Path(output) \
            .joinpath("tmp")
        logging.debug(f"Creating a temporary directory in {str(tmp_dir)}...")
        tmp_dir.mkdir(
            exist_ok = True,
            parents = True
        )

        # Read CleanSweep prepare file
        logging.debug(f"Reading CleanSweep prepare file in {str(prepare)}...")
        prepare_dict = joblib.load(prepare)

        # Filter

        logging.info(f"Filtering {str(input)}, contig {prepare_dict['chrom'][0]}...")

        vcf_filter = VCFFilter(
            random_state = seed,
            method = method
        )

        vcf_out = vcf_filter.fit(
            vcf = input,
            gaps = prepare_dict["gaps"],
            query = prepare_dict["chrom"][0],
            nucmer_snps = prepare_dict["snps"],
            tmp_dir = tmp_dir,
            n_coverage_sites = n_coverage_sites,
            min_depth = min_depth,
            min_alt_bc = min_alt_bc,
            min_ref_bc = min_ref_bc,
            max_overdispersion = max_overdispersion,
            downsampling = downsample,
            chains = n_chains,
            draws = n_draws,
            burn_in = n_burnin,
            threads = threads,
            engine = engine,
            overdispersion_bias = overdispersion_bias,
        )

        # Write the output VCF
        logging.debug(
            f'Writing filtered VCF to {str(outdir.joinpath("cleansweep.variants.vcf"))}...'
        )

        if variants:
            write_vcf(
                vcf = vcf_out,
                file = outdir.joinpath("cleansweep.variants.vcf"),
                header = VCF(str(input)).get_header(),
                chrom = prepare_dict['chrom'],
            )
        else:
            write_full_vcf(
                vcf = vcf_out,
                full_vcf = input,
                file = outdir.joinpath("cleansweep.variants.vcf"),
                header = VCF(str(input)).get_header(),
                chrom = prepare_dict['chrom'],
                min_dp = min_depth
            )

        # Save the filter and MCMC results
        vcf_filter.save(outdir.joinpath("cleansweep.filter.swp"))
        vcf_filter.save_samples(outdir.joinpath("cleansweep.posterior.swp"))

        logging.info("Done!")
