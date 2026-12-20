"""Alert rules. Declarative table + one predicate each. Rules are pure Python: no model call sits between a
detection and an alert. Each alert carries evidence frames, what was NOT observed, and an action."""
from dataclasses import dataclass, field, asdict
from .schema import hhmm, VEHICLES

DEFAULTS = {"loiter_min": 5, "quiet_start": 22, "quiet_end": 6, "crowd": 15, "block_min": 8, "repeat_visits": 3, "max_gap_min": 12}

RULES = {
 "fire":       ("critical", "Fire or smoke", "Any fire or smoke, any time"),
 "person_down":("critical", "Person down", "Person lying on the ground or motionless"),
 "intrusion":  ("critical", "Perimeter breach", "Person climbing, forcing or cutting, any time"),
 "violence":   ("critical", "Fight or assault", "People fighting"),
 "loitering":  ("high",     "Loitering", "Same person in one zone for N minutes in quiet hours, with no look in between that found the zone empty"),
 "after_hours":("medium",   "After-hours presence", "Unrecognised person on site in quiet hours"),
 "after_hours_vehicle":("medium", "After-hours vehicle", "Vehicle arriving in quiet hours"),
 "casing":     ("high",     "Repeat visits", "Same unknown vehicle makes N separate visits, each ending with a confirmed departure"),
 "blocking":   ("medium",   "Blocked access", "Vehicle stopped in a keep-clear zone for N minutes"),
 "crowd":      ("medium",   "Crowd gathering", "N or more people in one zone"),
 "unattended": ("medium",   "Unattended item", "Bag or package with nobody in view"),
 "drone":      ("low",      "Drone health", "Battery at or below 15% while airborne"),
}

@dataclass
class Alert:
    id: int; t: float; rule: str; severity: str; title: str; zone: str; message: str
    why: str; action: str; frames: list; task: dict | None = None; gap: float = 0
    entity: str = ""; updates: list = field(default_factory=list)
    def dict(self): return {**asdict(self), "time": hhmm(self.t)}

class Rules:
    def __init__(self, site, params=None):
        self.site, self.p = site, {**DEFAULTS, **(params or {})}
        self.open: dict[tuple, Alert] = {}; self.alerts: list[Alert] = []; self.known = set()

    def quiet(self, t):
        h = t / 3600 % 24; a, b = self.p["quiet_start"], self.p["quiet_end"]
        return (h >= a or h < b) if a > b else a <= h < b

    def fire(self, f, rule, zone, message, why, action, frames, key=None, cooldown=3600, task=True, gap=0, entity=""):
        k = (rule, zone, key); a = self.open.get(k)
        if a and f.t - (a.updates[-1]["t"] if a.updates else a.t) < cooldown:
            a.updates.append({"t": f.t, "frame": f.id}); a.frames = (a.frames + [f.id])[-12:]; return None
        sev, title, _ = RULES[rule]
        a = Alert(len(self.alerts)+1, f.t, rule, sev, title, zone, f"{message}, {hhmm(f.t)}.", why, action, list(frames)[-12:],
                  {"zone": zone, "until": f.t + (900 if sev in ("critical", "high") else 480), "entity": entity, "reason": title} if task and zone else None, gap, entity)
        self.open[k] = a; self.alerts.append(a); return a

    def check(self, f, obs, mem):
        out = []; add = lambda a: a and out.append(a); p = self.p; q = self.quiet(f.t)
        people = sum(o.count for _, o, _ in obs if o.kind == "person")
        for e, o, ev in obs:
            z, lab, A = o.zone, o.label(), o.activity
            here = f"at {z}" if z else "on site"
            if o.kind in ("fire", "smoke"):
                add(self.fire(f, "fire", z, f"{o.kind.capitalize()} {here}", f"{o.kind.capitalize()} reported in frame {f.id}. Safety rule, no dwell time required.",
                    "Call the fire service, clear the zone, and keep the drone upwind on station.", [f.id])); continue
            if o.kind == "person":
                guard = "guard" in o.attrs; cap = lab[0].upper() + lab[1:]
                if A == "lying on the ground":
                    add(self.fire(f, "person_down", z, f"{cap} down {here}", f"Posture '{A}' in frame {f.id}.", "Send a first-aider now, call an ambulance, and hold the drone overhead to guide them.", [f.id])); continue
                if A in ("climbing", "forcing entry"):
                    tool = [x for x in o.attrs if x in ("crowbar","bolt cutters","ladder")]
                    add(self.fire(f, "intrusion", z, f"{cap.split(' with ')[0]} {A} {here}", f"Activity '{A}'" + (f" with {tool[0]}" if tool else "") + f" in frame {f.id}.",
                        "Dispatch guards, sound the zone speaker, and call the police if entry is confirmed.", [f.id])); continue
                if A == "fighting":
                    add(self.fire(f, "violence", z, f"Fight {here}", f"Activity '{A}' in frame {f.id}.", "Dispatch guards in pairs and call the police.", [f.id])); continue
                if o.count >= p["crowd"]:
                    add(self.fire(f, "crowd", z, f"{'Crowd has grown to ' if o.count >= 4*p["crowd"] else ''}{o.count} people {'' if o.count >= 4*p["crowd"] else 'gathered '}{here}", f"{o.count} people counted in one zone; the threshold is {p['crowd']}.",
                        "Check for a planned event or evacuation drill. If neither, send a supervisor and keep exits clear.", [f.id], key=o.count >= 4*p["crowd"], cooldown=3600))
                if guard or not q: continue
                if e is None:
                    add(self.fire(f, "after_hours", z, f"{cap} {here} after hours", "Group on site in quiet hours.", "Verify with the on-call guard.", [f.id])); continue
                if e.dwell >= p["loiter_min"]*60 and len(e.stay_frames) >= 2 and e.max_gap <= p["max_gap_min"]*60:
                    blind = f" Longest unobserved stretch {e.max_gap/60:.0f} min." if e.max_gap > 90 else " Watched continuously."
                    why = f"Seen in {len(e.stay_frames)} frames over {e.dwell/60:.0f} min; no look at {z} in between found them gone." + blind
                    a = self.fire(f, "loitering", z, f"{cap} loitering {here}", why, "Challenge over the gate speaker and send a guard. Keep the drone on station until they leave.", e.stay_frames, key=e.sig, gap=e.max_gap, entity=e.id)
                    add(a)
                else:
                    lvl = self.site["zones"].get(z, {}).get("level")
                    add(self.fire(f, "after_hours", z, f"{cap} {here} after hours", f"Unrecognised person in a {lvl or 'monitored'} zone during quiet hours ({p['quiet_start']:02d}:00-{p['quiet_end']:02d}:00).",
                        "Hold the drone on this zone to see whether they stay or pass through.", [f.id], key=e.sig, entity=e.id))
            elif o.kind in VEHICLES and e is not None:
                n = len(e.visits)
                if n >= p["repeat_visits"] and ev == "return" and e.sig not in self.known:
                    times = ", ".join(hhmm(v.start) for v in e.visits)
                    add(self.fire(f, "casing", z, f"{lab[0].upper()+lab[1:]} back for visit {n} {here}", f"Separate visits began {times}. The vehicle was confirmed gone between them.",
                        "Capture the plate, check it against the visitor list, and brief the night guard.", [v.frames[0] for v in e.visits], key=(e.sig, n), entity=e.id))
                if q and ev in ("new", "return") and e.sig not in self.known:
                    add(self.fire(f, "after_hours_vehicle", z, f"{lab[0].upper()+lab[1:]} {here} after hours", f"First seen this visit at {hhmm(f.t)}, in quiet hours.", "Capture the plate and check it against tonight's bookings.", [f.id], key=e.sig, entity=e.id))
                if self.site["zones"].get(z, {}).get("no_stop") and e.dwell >= p["block_min"]*60 and A not in ("driving", "entering", "leaving"):
                    add(self.fire(f, "blocking", z, f"{lab[0].upper()+lab[1:]} blocking {z}", f"Stationary in a keep-clear zone for at least {e.dwell/60:.0f} min ({len(e.stay_frames)} sightings).",
                        "Contact the driver to move it. This is an emergency access route.", e.stay_frames, key=e.sig, entity=e.id))
            elif o.kind == "package" and people == 0:
                add(self.fire(f, "unattended", z, f"Unattended {o.label()} {here}", f"No person in view in frame {f.id}.", "Keep people clear and send a guard to inspect it.", [f.id]))
        b = f.telemetry.get("battery")
        if b is not None and b <= 15 and f.telemetry.get("mode") != "docked":
            add(self.fire(f, "drone", "", f"Drone battery {b:.0f}%", "Telemetry battery at or below 15% while airborne.", "Return to dock now. Coverage stops until the recharge ends.", [f.id], cooldown=2400, task=False))
        return out
