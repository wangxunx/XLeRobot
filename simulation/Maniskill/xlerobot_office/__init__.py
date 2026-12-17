"""XLeRobot in the reconstructed office (ManiSkill, CPU sim backend).

Importing this package registers (on top of the xlerobot_kitchen robot / agent):
  env  XLeOffice-Empty-v1         robot parked at the work desk, no task objects
  env  XLeOffice-HandoverBox-v1   marker / eraser / bread: giver -> receiver -> storage box
  env  XLeOffice-HandoverCup-v1   glue stick: giver -> receiver -> pen cup
"""

from . import office_env  # noqa: F401
from . import tasks  # noqa: F401
