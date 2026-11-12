"""The ``cleansweep`` command line."""

import argparse
from copy import deepcopy

from cleansweep.__version__ import __version__
from cleansweep.cli.align import AlignCommand
from cleansweep.cli.call import CallCmd
from cleansweep.cli.collection import CollectionCmd
from cleansweep.cli.commands import add_subcommand
from cleansweep.cli.filter import FilterCmd
from cleansweep.cli.inspect import InspectCmd
from cleansweep.cli.prepare import PrepareCmd


def main():
    """Parse the command line and run the subcommand."""
    parser = argparse.ArgumentParser("CleanSweep")
    parser.add_argument("--version", action="version", help="Prints version and exits.",
                        version=f"%(prog)s v{__version__}")

    commands = {
        "prepare": PrepareCmd(),
        "align": AlignCommand(),
        "filter": FilterCmd(),
        "call": CallCmd(),
        "inspect": InspectCmd(),
        "collection": CollectionCmd(),
    }

    subparsers = parser.add_subparsers()
    for name, command in commands.items():
        command.add_arguments(add_subcommand(name=name, subcommand=command,
                                             subparsers=subparsers))

    args = parser.parse_args()
    if not hasattr(args, "command"):
        parser.print_help()
        parser.exit(1)

    commands[args.command].run(**deepcopy(vars(args)))


if __name__ == "__main__":
    main()
