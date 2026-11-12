project = "CleanSweep"
author = "Marco Teixeira"
release = "2.0.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]

# NumPy-style docstrings. Attributes sections are rendered as instance-variable fields, so
# dataclass fields are not documented twice
napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_ivar = True

autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "sphinx_rtd_theme"
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
