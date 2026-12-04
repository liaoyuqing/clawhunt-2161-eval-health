"""cal eval-health: offline discrimination and calibration review.

The package reads a scoring snapshot (health score plus the 90 day churn
label), computes discrimination metrics with bootstrap confidence intervals
and writes a machine readable report plus PNG figures. Nothing here touches
an online system, a database or the network.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
