"""The agent loop: frame -> extract -> remember -> check rules -> index -> retask the drone. Strictly causal."""
from .extract import extract
from .index import Index
from .memory import Memory
from .rules import Rules
from .schema import hhmm, VEHICLES

class Agent:
    def __init__(self, site, params=None, coverage_aware=True, miss_needed=2):
        self.site = site; self.mem = Memory(coverage_aware, miss_needed=miss_needed)
        self.rules = Rules(site, params); self.index = Index(); self.frames = []; self.logs = []; self.task = None
        self._group = {}

    def step(self, f):
        if not f.objects: f.objects = extract(f.text, f.telemetry.get("zone", ""), list(self.site["zones"]))
        prev = {s: (e.visits[-1].start, e.last, e.visits[-1].end) for s, e in self.mem.entities.items()}
        obs = self.mem.observe(f); self.index.add(f, obs); self.frames.append(f)
        new = [self._log(f, e, o, ev) for e, o, ev in obs]; new = self._merge([x for x in new if x])
        alerts = self.rules.check(f, obs, self.mem)
        for a in alerts:
            if a.task and (self.task is None or self.task["until"] < f.t or a.severity in ("critical", "high")): self.task = a.task
        new += self._crowd(f, obs); self._follow(f); self.logs += new
        return new, alerts

    @staticmethod
    def _merge(new):
        """A first look at a full car park is one log line, not fifteen."""
        out, g = [], {}
        for x in new:
            if x["kind"] in VEHICLES and x["entity"].startswith("V"): g.setdefault((x["zone"], bool(x["note"])), []).append(x)
            else: out.append(x)
        for (z, _), v in g.items():
            if len(v) < 3: out += v
            else: out.append({**v[0], "text": f"{len(v)} vehicles parked at {z}, {v[0]['time']}.", "note": ", ".join(x["text"].split(" parked")[0].lower() for x in v), "entity": ""})
        return out

    def _crowd(self, f, obs):
        """Link a crowd across zones and flights: the old spot is in view and has emptied, a new spot has filled."""
        now = {z: 0 for z in f.visible}
        for _, o, _ in obs:
            if o.kind == "person" and o.zone in now: now[o.zone] += o.count
        out = []; N = self.rules.p["crowd"]; big = [z for z, n in now.items() if n >= N]
        src = getattr(self, "_where", None)
        if big:
            z = max(big, key=now.get)
            if src and src[0] != z and now.get(src[0], N) < .3 * src[1]:
                out.append({"t": f.t, "time": hhmm(f.t), "frame": f.id, "text": f"Crowd has moved from {src[0]} to {z}, {hhmm(f.t)}.", "note": f"{src[0]} held {src[1]} people, now {now[src[0]]}; {z} now holds {now[z]}.", "kind": "person", "zone": z, "entity": ""}); self._where = (z, now[z])
            elif not src or src[0] == z: self._where = (z, max(now[z], src[1] if src else 0))
        return out

    def _follow(self, f):
        """Retasking. If the person being watched has demonstrably left the held zone, stop holding it and
        search instead: neighbouring zones first. Without this the drone stares at an empty gate."""
        k = self.task
        if not k or not k.get("entity"): return
        e = next((e for e in self.mem.entities.values() if e.id == k["entity"]), None)
        if e is None: return
        if e.zone != k["zone"]: k.update(zone=e.zone, search=None)                       # found again elsewhere: follow
        elif e.visits[-1].end is not None and not k.get("search"):
            k["search"] = list(self.site.get("adjacent", {}).get(e.zone, []))
        elif e.visits[-1].end is None: k["search"] = None

    def _log(self, f, e, o, ev):
        lab = o.label(); cap = lab[0].upper() + lab[1:]; at = f" at {o.zone}" if o.zone else ""
        note = ""
        if e is None:
            k = (o.kind, o.zone); last = self._group.get(k)
            if last and (f.t - last[0] < 60 and o.count < 2*last[1] + 5 or f.t - last[0] < 2700 and abs(last[1]-o.count) < max(6, .5*last[1])): return None
            self._group[k] = (f.t, o.count)
        elif ev == "return":
            v = e.visits[-2]; note = f"Same spot as a vehicle seen {hhmm(v.start)}-{hhmm(v.last)}; likely but not confirmed the same one." if o.track else f"Visit {len(e.visits)} today." + (f" Previous visit {hhmm(v.start)}-{hhmm(v.last)}." if v else "")
        elif ev == "moved": note = f"Moved from {e.visits[-1].zones[-2]}."
        elif ev == "seen":
            if o.activity == getattr(e, "_act", ""): return None
        if e is not None: e._act = o.activity
        act = f" {o.activity}" if o.activity else ""
        verb = f" spotted{at}" if not act else f"{act}{at}"
        return {"t": f.t, "time": hhmm(f.t), "frame": f.id, "text": f"{cap}{verb}, {hhmm(f.t)}.", "note": note, "kind": o.kind, "zone": o.zone, "entity": e.id if e else ""}

    def entities(self, now=None):
        now = now if now is not None else (self.frames[-1].t if self.frames else 0); out = []
        for e in self.mem.entities.values():
            st, when = self.mem.status(e, now)
            out.append({"id": e.id, "label": e.label, "kind": e.kind, "zone": e.zone, "status": st, "when": when, "visits": [{"start": v.start, "last": v.last, "end": v.end, "zones": v.zones, "frames": v.frames} for v in e.visits]})
        return out

    def coverage(self):
        """zone -> merged [start, end] intervals in which it was actually visible"""
        out = {}
        for z in self.site["zones"]:
            iv = []
            for t in self.mem.cover.get(z, []):
                if iv and t - iv[-1][1] <= 61: iv[-1][1] = t
                else: iv.append([t, t])
            out[z] = iv
        return out
