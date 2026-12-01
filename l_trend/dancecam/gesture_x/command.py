"""What a controller hands to the camera for one frame."""
import math
from dataclasses import dataclass, field


def ema(current, target, dt, tau):
    return target if tau <= 0 else current + (1 - math.exp(-dt / tau)) * (target - current)


@dataclass
class Command:
    zoom: float
    pan_x: float = 0.0
    pan_y: float = 0.0
    anchor_x: float = 0.5
    anchor_y: float = 0.5
    label: str = "IDLE"
    mode: str = "IDLE"
    jump: float = 0.0
    events: list = field(default_factory=list)
    motion: str = "normal"
    direction: str = ""
