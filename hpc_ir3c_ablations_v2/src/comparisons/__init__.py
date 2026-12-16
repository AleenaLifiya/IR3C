"""comparisons/ -- the SHARED PROTOCOL only.

The I3Net and ArSSR adapters are deliberately absent from this package: the
ablations use IR3C alone, and those adapters import upstream repositories that
are not shipped. `protocol` -- the frozen splits, masks, evaluator, metric
definitions and interpolants -- is byte-identical to the workstation copy except
for its path constants.
"""
from . import protocol  # noqa: F401
