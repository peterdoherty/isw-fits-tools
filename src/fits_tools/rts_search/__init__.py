#  Copyright (C) 2026
#  Smithsonian Astrophysical Observatory, Cambridge, MA, USA
#  For conditions of distribution and use, see copyright notice in "copyright"

"""Random telegraph signal (RTS) search over a frame stack.

Every RTS definition (``params``: ``COMBINED``, ``PIPELINE_1_0``,
``INSPECT_P6B3``, ``NOISE``), the search with any of them (``search.search``,
``search.sweep``), one pixel's verdict explained (``explain.explain``), and
the results as rows and files (``catalog``, ``report``). ISW Inspect and
isw-characterize both use it, so that a pixel is RTS by one definition.

Imports only NumPy, SciPy, and the standard library. "Cube plan P6..." in
the comments refers to isw-inspect's
docs/archive/cube-analysis-development-plan.md, where the package was developed.
"""
