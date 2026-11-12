import argparse
from pathlib import Path

from cleansweep.cli.commands import Subcommand
from cleansweep.cli.options import add_filter_model_options, filter_parameters, log_to_file
from cleansweep.filter import LOG_NAME, CleanSweepFilter


class FilterCmd(Subcommand):
    """Calls the target strain's variants from plate sweep reads aligned with CleanSweep.

    Takes the BAM file of the reads aligned to the reference of `cleansweep prepare`, and the
    prepare file. Piles up the reads with bcftools mpileup, and decides which alleles the
    target strain carries at each candidate site: with the marker SNPs near the site, which
    tell which strain each read comes from, or, without nearby markers, from the allele
    depths.

    Writes cleansweep.variants.vcf.gz (all covered positions; PASS and LowRefBC lines are the
    target's variants), cleansweep.filter.csp (a summary for `cleansweep inspect`) and
    cleansweep.filter.log to the output directory.
    """

    def add_arguments(self, parser: argparse.ArgumentParser):

        io_grp = parser.add_argument_group("Input/Output", "Input and output options.")
        io_grp.add_argument("bam", type=str, help="Indexed BAM file of the reads aligned to "
                            "the reference of cleansweep prepare (with MD tags, as bwa mem "
                            "writes them).")
        io_grp.add_argument("prepare", type=str, help="Prepare file of cleansweep prepare "
                            "(cleansweep.prepare.swp).")
        io_grp.add_argument("output", type=str, help="Output directory.")
        io_grp.add_argument("--reference", type=str, default=None,
                            help="The reference FASTA the reads were aligned to. Defaults to "
                            "cleansweep.reference.fa in the folder of the prepare file.")
        io_grp.add_argument("--sample-name", type=str, default=None,
                            help="Sample name of the VCF. Defaults to the SM of the BAM "
                            "file's read group, or else the BAM file name.")
        io_grp.add_argument("--variants-only", action="store_true",
                            help="Write only the positions with candidate or called alleles. "
                            "By default every covered position is written, which "
                            "cleansweep collection needs.")
        io_grp.add_argument("--tmp-dir", type=str, default=None,
                            help="Directory for temporary files (the mpileup VCF). Defaults "
                            "to OUTPUT/tmp.")
        io_grp.add_argument("--keep-tmp", action="store_true",
                            help="Keep the temporary files. A later run with the same "
                            "temporary directory reuses the mpileup VCF if it was written "
                            "with the same commands.")
        io_grp.add_argument("--threads", "-t", type=int, default=1,
                            help="Worker processes (bcftools mpileup, read counting, site "
                            "estimation, VCF writing). 4 is a good value on a laptop. "
                            "Defaults to %(default)s.")
        io_grp.add_argument("--seed", "-s", type=int, default=23,
                            help="Random seed (gap positions and background sites). Defaults "
                            "to %(default)s.")
        io_grp.add_argument("--verbosity", "-V", type=int, choices=[0, 1, 2, 3, 4], default=1,
                            help="Logging verbosity, from 0 (errors) to 4 (debug). Defaults "
                            "to %(default)s.")

        add_filter_model_options(parser)

    def run(
        self,
        bam: str,
        prepare: str,
        output: str,
        reference: str = None,
        sample_name: str = None,
        variants_only: bool = False,
        tmp_dir: str = None,
        keep_tmp: bool = False,
        verbosity: int = 1,
        **kwargs
    ):
        outdir = Path(output)
        outdir.mkdir(parents=True, exist_ok=True)
        with log_to_file(outdir.joinpath(LOG_NAME), verbosity):
            CleanSweepFilter(filter_parameters(kwargs)).run(
                bam=bam, prepare=prepare, output=outdir, reference=reference,
                sample_name=sample_name, variants_only=variants_only, tmp_dir=tmp_dir,
                keep_tmp=keep_tmp, progress=True)
