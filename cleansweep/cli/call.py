import argparse
import sys

from cleansweep.call import CleanSweepCall
from cleansweep.cli.commands import Subcommand
from cleansweep.cli.options import add_filter_model_options, filter_parameters


class CallCmd(Subcommand):
    """Calls the target strain's variants from plate sweep reads, end to end.

    Runs cleansweep prepare (builds the alignment reference and finds the markers and gaps),
    cleansweep align (aligns the reads with bwa mem) and cleansweep filter (calls the target's
    variants) in one command. Each step writes to its own subfolder of the output directory:
    prepare/, align/ and filter/. The target's variants are the PASS and LowRefBC lines of
    filter/cleansweep.variants.vcf.gz.
    """

    def add_arguments(self, parser: argparse.ArgumentParser):

        io_grp = parser.add_argument_group("Input/Output", "Input and output options.")
        io_grp.add_argument("reference", type=str,
                            help="FASTA of the target strain, or its name in the StrainGST "
                            "results if --file is given.")
        io_grp.add_argument("--reads", type=str, nargs="+", required=True,
                            help="One or two FASTQ files of plate sweep reads (two for "
                            "paired-end reads).")
        io_grp.add_argument("--output", "-o", type=str, required=True,
                            help="Output directory.")
        io_grp.add_argument("--background", "-b", type=str, nargs="*", default=None,
                            help="FASTAs of the background strains (the other strains in the "
                            "plate sweep). Ignored with --file.")
        io_grp.add_argument("--file", "-f", type=str, nargs="+", default=None,
                            help="StrainGST result files of the sample. The target is the "
                            "strain named in REFERENCE; every other strain detected is a "
                            "background strain. Needs --database.")
        io_grp.add_argument("--database", "-db", type=str, default=None,
                            help="Folder of the StrainGST database, where the FASTA of each "
                            "strain ([strain].fa) is found.")
        io_grp.add_argument("--sample-name", type=str, default=None,
                            help="Sample name of the VCF. Defaults to the name of the output "
                            "directory.")
        io_grp.add_argument("--variants-only", action="store_true",
                            help="Write only the positions with candidate or called alleles "
                            "to the VCF (cleansweep collection needs every position).")
        io_grp.add_argument("--tmp-dir", type=str, default=None,
                            help="Folder for temporary files. Defaults to a tmp/ folder in "
                            "each step's folder.")
        io_grp.add_argument("--keep-tmp", action="store_true", help="Keep temporary files.")
        io_grp.add_argument("--threads", "-t", type=int, default=1,
                            help="bwa threads and filter worker processes. Defaults to "
                            "%(default)s.")
        io_grp.add_argument("--seed", "-s", type=int, default=23,
                            help="Random seed. Defaults to %(default)s.")
        io_grp.add_argument("--verbosity", "-V", type=int, choices=[0, 1, 2, 3, 4], default=1,
                            help="Logging verbosity, from 0 (errors) to 4 (debug). Defaults "
                            "to %(default)s.")

        prepare_grp = parser.add_argument_group("Prepare options")
        prepare_grp.add_argument("--min-identity", "-mi", type=float, default=0.95,
                                 help="Background regions aligning to the target with at "
                                 "least this identity (0-1) are masked. Defaults to "
                                 "%(default)s.")
        prepare_grp.add_argument("--min-length", "-ml", type=int, default=150,
                                 help="... and at least this length (bp). The insert size is a "
                                 "good value. Defaults to %(default)s.")

        align_grp = parser.add_argument_group("Align options")
        align_grp.add_argument("--strictness", type=int, default=6,
                               help="Multiplier of the bwa mem mismatch, gap, clipping and "
                               "unpaired penalties. Defaults to %(default)s.")

        add_filter_model_options(parser)

    def run(
        self,
        reference: str,
        reads: list,
        output: str,
        background: list = None,
        file: list = None,
        database: str = None,
        sample_name: str = None,
        variants_only: bool = False,
        tmp_dir: str = None,
        keep_tmp: bool = False,
        verbosity: int = 1,
        min_identity: float = 0.95,
        min_length: int = 150,
        strictness: int = 6,
        **kwargs
    ):
        if len(reads) > 2:
            raise SystemExit(f"cleansweep call: --reads takes one or two FASTQ files, got "
                             f"{len(reads)}.")
        CleanSweepCall(min_identity=min_identity, min_length=min_length, strictness=strictness,
                       filter_parameters=filter_parameters(kwargs)).run(
            reference=reference, reads=reads, output=output, background=background,
            straingst_files=file, database=database, sample_name=sample_name,
            variants_only=variants_only, tmp_dir=tmp_dir, keep_tmp=keep_tmp,
            verbosity=verbosity, progress=True, command=" ".join(sys.argv))
