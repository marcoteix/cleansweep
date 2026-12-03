"""Base class and helpers for CleanSweep subcommands."""
import argparse
from abc import ABCMeta, abstractmethod
import textwrap

class Subcommand(metaclass=ABCMeta):
    """Base class for a CleanSweep subcommand.

    Each subcommand declares its command-line options in :meth:`add_arguments`
    and does its work in :meth:`run`. The class docstring of a subclass is used
    as the help text of the subcommand: its first paragraph is the short help
    shown by ``cleansweep --help`` and the full docstring is the description
    shown by ``cleansweep <subcommand> --help``.
    """

    def __init__(self):
        pass

    def add_arguments(self, parser: argparse.ArgumentParser):
        """Add the options of this subcommand to a parser.

        Parameters
        ----------
        parser : argparse.ArgumentParser
            Parser of the subcommand. The default implementation adds nothing.
        """
        pass

    @abstractmethod
    def run(self, *args, **kwargs):
        """Run the subcommand.

        Parameters
        ----------
        *args, **kwargs
            Parsed command-line options, passed as keyword arguments named after
            the option destinations.
        """
        pass

def add_subcommand(
    name: str,
    subcommand: Subcommand,
    subparsers: argparse._SubParsersAction,
    **kwargs
) -> argparse.ArgumentParser:
    """Register a subcommand and return its parser.

    The help and description of the subcommand are taken from the class
    docstring of ``subcommand`` (see :class:`Subcommand`). The parser stores the
    subcommand name in the ``command`` attribute of the parsed arguments.

    Parameters
    ----------
    name : str
        Name of the subcommand on the command line (e.g. ``"filter"``).
    subcommand : Subcommand
        Instance of the subcommand.
    subparsers : argparse._SubParsersAction
        Object returned by :meth:`argparse.ArgumentParser.add_subparsers`.
    **kwargs
        Extra keyword arguments for ``subparsers.add_parser``.

    Returns
    -------
    argparse.ArgumentParser
        Parser of the new subcommand, to which options can be added.
    """

    if hasattr(subcommand.__class__, '__doc__'):
        subcommand_doc = subcommand.__class__.__doc__
        first_help_line = subcommand_doc.strip().split('\n\n')[0].strip()

        kwargs['help'] = first_help_line
        kwargs['description'] = textwrap.dedent(subcommand_doc)

    parser = subparsers.add_parser(name, **kwargs)
    parser.set_defaults(command=name)

    return parser
