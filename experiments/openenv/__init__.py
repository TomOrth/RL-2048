"""OpenEnv integration package with an SDK-free local game core.

Import ``Game2048`` from :mod:`experiments.openenv.game` for lightweight
in-process rollouts. SDK-backed models, adapters, clients, and server modules
are deliberately not imported here.
"""

from experiments.openenv.game import Game2048

__all__ = ["Game2048"]
