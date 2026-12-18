"""phack: the engine of p-hacking-lab, a lab that studies and opposes p-hacking.

An instrumented multiverse engine for auditing specification search and for
evaluating whether AI research agents p-hack.
"""
__version__ = "0.5.1"
from . import core, grid, search, inference, procedures, race, report, theatre, polyglot  # noqa: F401
