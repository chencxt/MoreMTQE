"""MoreMTQE: Reference-free Machine Translation Quality Estimation toolkit (COMET).

Public API:
    - :func:`moremtqe.pipeline.evaluate_translations`
    - :func:`moremtqe.scoring.analyze_scores`
    - :func:`moremtqe.formatting.build_translations`
"""

from __future__ import annotations

# Keep the package import light so ``python -m moremtqe.setup`` can run without
# importing setup twice.  Runtime activation happens when setup is imported or
# through ensure_runtime_for_scoring() in scoring/entry-point code.
__version__ = "2.5.0"

__all__ = ["__version__"]
