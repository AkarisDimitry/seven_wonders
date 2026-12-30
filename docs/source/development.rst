Development
===========

Verification
------------

.. code-block:: bash

   pip install -e ".[dev,docs,examples]"
   pytest
   ruff check src tests examples main.py
   sphinx-build -W -b html docs/source docs/_build/html

Tests cover repeatable seed behavior, nonnegative credits, bounded stocks, invalid-action atomicity, directional passing, recycling, game completion, serial/process-pool result equality, tie-credit accounting and JSON output.

The maintained Python package uses the standard library. The original historical files are grouped in legacy, while all demonstrations use the original Harbor Cities scenario.
