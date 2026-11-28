"""
Location of data files
======================

Use as ::

    from adjp.data.files import *

"""

__all__ = [
    "MDANALYSIS_LOGO",  # example file of MDAnalysis logo
]

import importlib.resources

data_directory = importlib.resources.files("adjp") / "data"

MDANALYSIS_LOGO = data_directory / "mda.txt"
