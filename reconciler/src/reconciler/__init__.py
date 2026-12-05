"""Problem A: The Reconciler — Scalable Entity Resolution for Company Registers."""

from .matcher import Reconciler, reconcile_files
from .models import MatchPair, ReconcileConfig, ReconcileStats

__all__ = [
    "MatchPair",
    "ReconcileConfig",
    "ReconcileStats",
    "Reconciler",
    "reconcile_files",
]
__version__ = "1.0.0"
