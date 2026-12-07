"""XLeRobot kitchen pick-and-place pipeline for ManiSkill (CPU sim backend).

Importing this package registers:
  agent  xlerobot_front       XLeRobot with front-mounted arms (matches the real robot)
  env    XLeKitchen-Empty-v1  robot parked at a RoboCasa counter, no task objects
  env    XLeKitchen-PnPBread-v1 / PnPFruit-v1 / PnPMug-v1   pick-and-place tasks
"""

from . import kitchen_env  # noqa: F401
from . import tasks  # noqa: F401
