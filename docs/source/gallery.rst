Examples and gallery
====================

Recorded simulation and tournament
----------------------------------

.. figure:: ../../examples/results/harbor_strategy.gif
   :alt: Animated score trajectories, resource inventory, market prices and project composition, with tournament win shares
   :width: 100%

   The recorded single-game run uses seed 31, four strategies, four seasons and sixteen turns. A separate tournament performs 240 independent seeded games with seat rotation. Each chart uses actual simulated states and measured strategy outcomes.

For these configured weights and rules, research obtained approximately 71.9% of the split win share, balanced 19.0%, economy 9.0%, and growth 0.2%. The result illustrates the tradeoffs of the specified policies and scoring weights.

.. code-block:: bash

   pip install -e ".[examples]"
   python examples/render_gallery.py

The example writes the single-game history and tournament summary to tournament.json.
