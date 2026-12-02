"""Sphinx configuration for the CleanSweep documentation."""
from cleansweep.__version__ import __version__

project = "CleanSweep"
author = "Marco Teixeira"
copyright = "2024, Marco Teixeira"
release = __version__
version = __version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
]

# Docstrings follow the NumPy style
napoleon_google_docstring = False
napoleon_numpy_docstring = True

# `name` in docstrings links to the Python object with that name
default_role = "py:obj"

autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "sphinx_rtd_theme"
html_title = f"CleanSweep {__version__}"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
