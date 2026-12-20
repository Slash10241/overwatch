"""Shared types. Simulated text frames and real video frames both become a Frame, so one agent handles both."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict

VEHICLES = {"car", "van", "truck", "bus", "motorcycle", "bicycle"}

@dataclass
class Obj:
    kind: str                       # person, car, van, truck, fire, smoke, animal, package ...
    zone: str = ""
    color: str = ""
    make: str = ""                  # "Ford F150"
    attrs: list = field(default_factory=list)      # "dark hoodie", "hi-vis", "guard"
    activity: str = ""              # standing, climbing, parked ...
    count: int = 1
    track: str = ""                 # stable id when the vision stage supplies one
    box: list | None = None
    conf: float = 1.0

    def label(self) -> str:
        if self.kind == "person":
            if self.count > 1: return f"{self.count} people"
            who = "guard" if "guard" in self.attrs else "person"
            a = [x for x in self.attrs if x != "guard"]
            held = ("torch", "flashlight", "crowbar", "bolt cutters", "ladder", "backpack")
            worn = [x for x in a if x not in held]; carried = [x for x in a if x in held]
            return who + (f" in {' and '.join(worn)}" if worn else "") + (f" with {' and '.join(carried)}" if carried else "")
        noun = self.kind
        if self.kind == "animal" and self.make: return self.make if self.count == 1 else f"{self.count} {self.make}s"
        if self.make:
            noun = self.make if self.make in ("Ford F150", "pickup", "box truck", "minivan") or self.kind == "car" else f"{self.make} {self.kind}"
        s = " ".join(x for x in (self.color, noun) if x)
        return f"{self.count} {s}s" if self.count > 1 else s

@dataclass
class Frame:
    id: int
    t: float                        # seconds since midnight of day one
    text: str
    telemetry: dict                 # zone, lat, lon, alt, battery, mode
    visible: list                   # zones the camera could actually see in this frame
    objects: list = field(default_factory=list)
    flight: str = ""
    img: str = ""
    caption: str = ""               # free-text VLM caption, if any

    def dict(self): return asdict(self)

def hhmm(t: float, sec=False) -> str:
    t = int(round(t)); h, m, s = t // 3600 % 24, t // 60 % 60, t % 60
    return f"{h:02d}:{m:02d}" + (f":{s:02d}" if sec else "")
