"""Check that the user guide documents every command-line option."""
import argparse
from pathlib import Path

import pytest

from cleansweep.cli.align import AlignCommand
from cleansweep.cli.collection import CollectionCmd
from cleansweep.cli.filter import FilterCmd
from cleansweep.cli.inspect import InspectCmd
from cleansweep.cli.prepare import PrepareCmd

USER_GUIDE = Path(__file__).parents[1] / "docs" / "user_guide.rst"
COMMANDS = {
    "prepare": PrepareCmd,
    "align": AlignCommand,
    "filter": FilterCmd,
    "inspect": InspectCmd,
    "collection": CollectionCmd,
}


def guide_section(command):
    """Text of the user guide section of a command (from its title to the next title)."""
    lines = USER_GUIDE.read_text().splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"{command}: "))
    end = next(
        (i for i in range(start + 2, len(lines)) if set(lines[i]) == {"-"} and lines[i - 1]),
        len(lines),
    )
    return "\n".join(lines[start:end - 1])


@pytest.mark.parametrize("command", COMMANDS)
def test_every_option_is_documented(command):
    parser = argparse.ArgumentParser()
    COMMANDS[command]().add_arguments(parser)
    section = guide_section(command)

    missing = []
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        # Each option is written as ``--long``, ``-short``; positionals as ``name``
        names = action.option_strings or [action.dest]
        row = ", ".join(f"``{name}``" for name in names)
        if f"* - {row}\n" not in section + "\n":
            missing.append(row)

    assert not missing, f"Not in the {command} options table of {USER_GUIDE.name}: {missing}"
