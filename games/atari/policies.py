"""Former home of the Atari policy shells.

``neural_dqn``, ``reinforce`` and ``lstm`` are now registered by ``framework/``
for every game.  The old class names are re-exported so existing imports keep
working.
"""

from __future__ import annotations

from framework.dqn import NeuralDQNPolicy
from framework.lstm import LSTMCoreEvolutionPolicy as LSTMEvolutionPolicy
from framework.reinforce import DiscreteREINFORCEPolicy as REINFORCEPolicy

__all__ = ["LSTMEvolutionPolicy", "NeuralDQNPolicy", "REINFORCEPolicy"]
