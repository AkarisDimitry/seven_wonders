API reference
=============

Game model
----------

.. automodule:: harbor_cities.projects
   :members: Project, create_deck

.. automodule:: harbor_cities.engine
   :members: City, Action, Snapshot, DraftGame

Tournament API
--------------

.. automodule:: harbor_cities.simulation
   :members: GameResult, StrategyStats, Tournament, simulate, run_tournament, write_report

Each turn validates actions before changing the live game state. Each tournament rotates strategy seats and uses independent seeds. Tied winners split credit. Parallel execution collects results in deterministic job order and writes one caller-selected report.
