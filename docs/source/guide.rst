User guide
==========

Installation
------------

.. code-block:: bash

   pip install git+https://github.com/AkarisDimitry/seven_wonders.git
   harbor-cities --seed 31 --output game.json
   harbor-cities --games 240 --workers 4 --output tournament.json

Choose between two and eight cities and the balanced, growth, research, economy, community and random strategies. The default scenario has four seasons of four turns each.

Original scenario rules
-----------------------

Cities harvest materials, energy and water, and receive income at the start of each turn. Each selects one affordable project to build or a project to recycle. Missing resources are purchased from a common market. Prices react to aggregate purchases on the following turn.

Remaining projects pass to neighboring cities, with direction alternating by season. Completed projects contribute points, research, community, production and income. Final scores combine project points, research/community synergy, community, category diversity and treasury.

Historical reference files are organized in the legacy directory. The maintained engine uses original coastal-city project templates and original scoring.
