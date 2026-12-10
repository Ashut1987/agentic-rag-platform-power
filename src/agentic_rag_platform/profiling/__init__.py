"""Corpus profiling + strategy selection (accelerator onboarding MVP).

The selector submodule is imported explicitly (``profiling.selector``)
so running it as ``python -m agentic_rag_platform.profiling.selector``
does not double-import it through this package.
"""

from .fingerprint import profile_data_dir, profile_documents
from .models import ClientRequirement, CorpusFingerprint, Recommendation

__all__ = [
    "ClientRequirement",
    "CorpusFingerprint",
    "Recommendation",
    "profile_data_dir",
    "profile_documents",
]
