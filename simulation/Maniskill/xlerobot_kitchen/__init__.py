"""XLeRobot kitchen pick-and-place pipeline for ManiSkill (CPU sim backend).

Importing this package registers the envs:
  XLeKitchen-Empty-v1   robot parked at a RoboCasa counter, no task objects
"""

from . import kitchen_env  # noqa: F401
