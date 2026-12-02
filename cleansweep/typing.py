"""Type aliases shared across CleanSweep modules."""
from typing import Union
from pathlib import Path

#: A path to a file, given either as a string or as a :class:`pathlib.Path`.
File = Union[str, Path]

#: A path to a directory, given either as a string or as a :class:`pathlib.Path`.
Directory = Union[str, Path]
