"""Entry point of the ``cleansweep`` command-line tool."""
from cleansweep.cli.filter import FilterCmd
from cleansweep.cli.prepare import PrepareCmd
from cleansweep.cli.inspect import InspectCmd
from cleansweep.cli.collection import CollectionCmd
from cleansweep.cli.align import AlignCommand
from cleansweep.cli.commands import add_subcommand
from cleansweep.__version__ import __version__
import argparse
from copy import deepcopy

def main():
    """Parse the command line and run the requested CleanSweep subcommand.

    Builds an :mod:`argparse` parser with one subparser per subcommand
    (``prepare``, ``align``, ``filter``, ``inspect`` and ``collection``), then
    calls the ``run`` method of the chosen subcommand with the parsed options as
    keyword arguments. Exits with an error message if no subcommand is given.
    """
    parser = argparse.ArgumentParser("CleanSweep")

    parser.add_argument(
        "--version",
        action = "version",
        help = "Prints version and exits.",
        version = f"%(prog)s v{__version__}"
    )

    filter_cmd = FilterCmd()
    prepare_cmd = PrepareCmd()
    inspect_cmd = InspectCmd()
    collection_cmd = CollectionCmd()
    align_cmd = AlignCommand()

    # A subcommand is required: without one there is nothing to run
    subparsers = parser.add_subparsers(
        dest = "command",
        metavar = "command",
        required = True
    )

    for name, cmd in zip(
        [
            "filter",
            "prepare",
            "inspect",
            "collection",
            "align"
        ],
        [
            filter_cmd,
            prepare_cmd,
            inspect_cmd,
            collection_cmd,
            align_cmd
        ]
    ):
        cmd_parser = add_subcommand(
            name = name,
            subcommand = cmd,
            subparsers = subparsers
        )
        cmd.add_arguments(cmd_parser)

    args = parser.parse_args()

    kwargs = deepcopy(vars(args))

    if args.command == "filter":
        filter_cmd.run(**kwargs)
    elif args.command == "prepare":
        prepare_cmd.run(**kwargs)
    elif args.command == "inspect":
        inspect_cmd.run(**kwargs)
    elif args.command == "collection":
        collection_cmd.run(**kwargs)
    elif args.command == "align":
        align_cmd.run(**kwargs)

if __name__ == "__main__":
    main()
