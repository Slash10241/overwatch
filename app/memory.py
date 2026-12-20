"""Coverage-aware memory.

The drone is one moving camera. "Not in this frame" means one of two different things:
   the zone was in view and the object was gone   -> evidence of absence
   the zone was not in view                       -> no evidence at all
Memory keeps both the sightings and the coverage (which zones were visible, when), so a visit ends only
when the agent has *looked and not found*, never just because time passed."""
from bisect import bisect_right
from dataclasses import dataclass, field
from .schema import Obj, VEHICLES

@dataclass
class Visit:
    start: float; last: float; zones: list
    end: float | None = None            # time absence was confirmed
    frames: list = field(default_factory=list)

@dataclass
class Entity:
    id: str; sig: str; kind: str; label: str; zone: str
    visits: list = field(default_factory=list)
    stay_start: float = 0               # first sighting of the current uninterrupted stay in `zone`
    stay_frames: list = field(default_factory=list)
    max_gap: float = 0                  # longest unobserved stretch inside the current stay
    misses: int = 0                     # consecutive looks at `zone` that did not find it
    activity: str = ""
    @property
    def last(self): return self.visits[-1].last
    @property
    def dwell(self): return self.last - self.stay_start

class Memory:
    def __init__(self, coverage_aware=True, gap=1800, person_gap=1200, miss_needed=1):
        self.ca, self.gap, self.pgap, self.miss_needed = coverage_aware, gap, person_gap, miss_needed
        self.entities: dict[str, Entity] = {}
        self.cover: dict[str, list] = {}        # zone -> list of times it was visible
        self.peak: dict[str, tuple] = {}        # zone -> (count, t, frame)
        self.n = 0

    # ---- coverage -------------------------------------------------------
    def last_look(self, zone, t=1e18):
        c = self.cover.get(zone, []); i = bisect_right(c, t)
        return c[i-1] if i else None
    def next_look(self, zone, t):
        c = self.cover.get(zone, []); i = bisect_right(c, t)
        return c[i] if i < len(c) else None
    def looks(self, zone, a, b):
        c = self.cover.get(zone, []); return c[bisect_right(c, a-1e-6):bisect_right(c, b)]

    # ---- identity -------------------------------------------------------
    @staticmethod
    def sig(o: Obj):
        if o.track: return o.track
        if o.kind == "person":
            # tools come and go between sightings; clothing is the identity cue
            a = [x for x in o.attrs if x not in ("torch","flashlight","crowbar","bolt cutters","ladder","backpack")]
            return "person|" + ",".join(sorted(a))
        return f"{o.kind}|{o.color}|{o.make}"

    def observe(self, f):
        """Update memory with a frame. Returns [(entity, obj, event)], event in new / return / moved / seen."""
        for z in f.visible: self.cover.setdefault(z, []).append(f.t)
        out, seen = [], set()
        for o in f.objects:
            if o.count > 1 or o.track == "group" or o.kind in ("fire", "smoke", "package", "animal"):
                out.append((None, o, "group" if o.count > 1 or o.track == "group" else "seen")); continue
            s = self.sig(o); n = 2
            while s in seen: s = self.sig(o) + f"#{n}"; n += 1     # two look-alikes in one frame are two entities
            seen.add(s)
            out.append(self._see(s, o, f))
        if self.ca: self._absences(f, seen)
        return out

    def _see(self, s, o, f):
        e = self.entities.get(s); lim = self.pgap if o.kind == "person" else self.gap
        if e is None:
            self.n += 1
            e = self.entities[s] = Entity(o.track or f"E{self.n}", s, o.kind, o.label(), o.zone, [Visit(f.t, f.t, [o.zone], None, [f.id])], f.t, [f.id], 0, 0, o.activity)
            return e, o, "new"
        v = e.visits[-1]; silent = f.t - v.last
        if self.ca: fresh = v.end is not None and silent >= lim
        else: fresh = silent >= lim
        # a person with no distinguishing feature cannot be re-identified over a long blind gap
        if o.kind == "person" and not o.track and silent >= lim: fresh = True
        ev = "seen"
        if fresh:
            e.visits.append(Visit(f.t, f.t, [o.zone], None, [f.id])); ev = "return"
        else:
            v.last = f.t; v.end = None; v.frames.append(f.id)
            if v.zones[-1] != o.zone: v.zones.append(o.zone); ev = "moved"
        if fresh or e.zone != o.zone or e.misses >= self.miss_needed:
            e.stay_start, e.stay_frames, e.max_gap = f.t, [f.id], 0
        else:
            e.max_gap = max(e.max_gap, silent); e.stay_frames.append(f.id)
        e.zone, e.misses, e.activity = o.zone, 0, o.activity
        return e, o, ev

    def _absences(self, f, seen):
        for s, e in self.entities.items():
            iv = f.telemetry.get('in_view')       # video tracks know whether their own spot was in frame
            if s not in seen and (e.id in iv if iv is not None else e.zone in f.visible):
                e.misses += 1
                if e.misses >= self.miss_needed and e.visits[-1].end is None: e.visits[-1].end = f.t

    def status(self, e: Entity, now: float):
        """What can honestly be said about an entity right now."""
        v = e.visits[-1]
        if v.end is not None: return "left", v.end
        look = self.last_look(e.zone, now)
        return ("present", v.last) if look is not None and look - v.last < 1 and now - v.last < 120 else ("unverified", v.last)
