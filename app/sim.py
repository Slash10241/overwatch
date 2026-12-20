"""Simulated property. A world with ground truth, a drone that sees one zone per minute, and a docked recharge.
The agent only ever receives what the drone would: a text description and telemetry."""
import random
from dataclasses import dataclass
from .agent import Agent
from .schema import Frame
from .site import SIM

M = 60; H = 3600
ROUTE = ["car park", "garage", "loading dock", "warehouse", "main gate", "driveway", "east fence"]
EMPTY = ["{z} clear, no people or vehicles", "nothing moving at {z}, no people", "{z} quiet, no activity"]

@dataclass
class Actor:
    key: str; what: str; steps: list            # steps: (start, end, zone, activity phrase)
    truth: str = ""                             # ground-truth incident type, "" = benign
    visits: int = 1
    def at(self, t):
        return next((s for s in self.steps if s[0] <= t < s[1]), None)

def hm(h, m=0): return h*H + m*M

def hero_day():
    """06:00 to 06:00. Written by hand: ordinary traffic plus incidents that need memory to catch."""
    A = Actor
    return [
     A("f150", "blue Ford F150 pickup", [(hm(7,50),hm(7,56),"main gate","entering"),(hm(7,56),hm(9,20),"garage","parked"),
        (hm(11,50),hm(11,55),"main gate","entering"),(hm(11,55),hm(13,30),"garage","parked")], visits=2),
     A("civic", "red Honda Civic", [(hm(8,45),hm(8,50),"main gate","entering"),(hm(8,50),hm(17,55),"car park","parked")]),
     A("camry", "white Toyota Camry", [(hm(8,55),hm(18,10),"car park","parked")]),
     A("staff", "2 workers in hi-vis", [(hm(9,40),hm(11,10),"loading dock","unloading pallets"),(hm(13,45),hm(15,5),"warehouse","walking past the doors")]),
     A("sprinter", "white Mercedes Sprinter van", [(hm(9,45),hm(9,48),"main gate","entering"),(hm(9,48),hm(11,12),"loading dock","parked, unloading")]),
     A("worker", "person in hi-vis", [(hm(14,45),hm(15,8),"loading dock","lying on the ground, motionless")], "person_down"),
     A("isuzu", "white Isuzu box truck", [(hm(15,48),hm(16,14),"driveway","stopped, blocking the fire lane")], "blocking"),
     A("sedan", "grey sedan", [(hm(18,48),hm(18,58),"main gate","stopped with engine running"),(hm(20,47),hm(20,58),"main gate","stopped with engine running"),
        (hm(22,48),hm(22,59),"main gate","stopped with engine running")], "casing", 3),
     A("guard", "security guard with torch", [(hm(21,45),hm(21,58),"main gate","patrolling"),(hm(21,58),hm(22,12),"driveway","patrolling"),
        (hm(26,45),hm(26,58),"warehouse","patrolling"),(hm(26,58),hm(27,14),"loading dock","patrolling")]),
     A("loiterer", "person in dark hoodie", [(hm(23,54),hm(24,9),"main gate","standing by the keypad"),(hm(24,9),hm(24,12),"east fence","walking along the fence"),
        (hm(24,12),hm(24,16),"east fence","climbing the fence with bolt cutters")], "loitering"),
     A("deer", "deer", [(hm(27,46),hm(28,10),"east fence","standing near the fence")]),
     A("smoke", "smoke rising from the roof", [(hm(28,50),hm(29,20),"garage","")], "fire"),
    ]

def random_day(rng: random.Random):
    """Day for the evaluation. Same kinds of actors at random times, including look-alikes and all-day parkers."""
    A, out = Actor, []
    cols, models = ["blue","red","white","black","silver","green"], ["Ford F150 pickup","Honda Civic","Toyota Camry","BMW","Tesla"]
    combos = rng.sample([(c, m) for c in cols for m in models], 7)
    for i, (c, m) in enumerate(combos):                    # staff and visitors, 1-2 real visits with long stays
        t, steps, n = hm(6, 30) + rng.randrange(0, 180)*M, [], rng.choice([1, 1, 2])
        for _ in range(n):
            d = rng.randrange(60, 300)*M; steps.append((t, t+d, rng.choice(["car park", "garage"]), "parked")); t += d + rng.randrange(120, 240)*M
        out.append(A(f"v{i}", f"{c} {m}", steps, visits=n))
    t, steps = hm(15) + rng.randrange(0, 120)*M, []         # casing vehicle: 3 short stops
    for _ in range(3): steps.append((t, t+rng.randrange(40, 60)*M, "main gate", "stopped")); t += rng.randrange(110, 150)*M
    if rng.random() < .6: out.append(A("case", "grey sedan", steps, "casing", 3))
    for i in range(rng.choice([1, 2])):                     # real loiterers
        t = hm(22, 30) + rng.randrange(0, 390)*M; z = rng.choice(["main gate", "warehouse", "loading dock", "car park"])
        out.append(A(f"l{i}", f"person in {['dark hoodie','grey hoodie'][i]}", [(t, t+rng.randrange(12, 25)*M, z, "standing")], "loitering"))
    for i in range(3):                                      # two different passers-by who look the same, minutes apart
        t = hm(22, 30) + rng.randrange(0, 400)*M; z = rng.choice(["main gate", "driveway"])
        g = rng.randrange(5, 9)*M; w = ["person in dark jacket", "person in red jacket", "person in blue jacket"][i]
        out += [A(f"p{i}a", w, [(t, t+2*M, z, "walking")]), A(f"p{i}b", w, [(t+g, t+g+2*M, z, "walking")])]
    t = hm(23) + rng.randrange(0, 350)*M; out.append(A("c", "person in black hoodie", [(t, t+rng.randrange(4, 10)*M, "east fence", "climbing the fence")], "intrusion"))
    t = hm(22) + rng.randrange(0, 400)*M; out.append(A("guard", "security guard with torch", [(t, t+25*M, "warehouse", "patrolling")]))
    return out

def airborne(t): return t // M % 60 >= 45 or t // M % 60 <= 15

def run(actors, agent: Agent, t0=hm(6), t1=hm(30), closed_loop=True, miss=0.0, drop_attr=0.0, seed=0):
    rng = random.Random(seed); fid = 0; step = 0; hold0 = None; events = []
    for t in range(t0, t1, M):
        if not airborne(t): step = 0; agent.task = None; hold0 = None; continue
        zone = ROUTE[step % len(ROUTE)]; mode = "patrol"
        task = agent.task if closed_loop else None
        if task and task["until"] >= t:
            if hold0 is None or hold0[0] != task["zone"]: hold0 = (task["zone"], t - M)
            if task.get("search"):
                zone, mode = task["search"][((t - hold0[1]) // M) % len(task["search"])], "search"
            # hold 2 minutes in 3; spend the third on the normal route so the rest of the site does not go dark
            elif ((t - hold0[1]) // M) % 3 != 1: zone, mode = task["zone"], "hold"
            else: step += 1
        else: step += 1; hold0 = None; agent.task = None
        m = (t // M - 45) % 60; battery = round(100 - m * 2.4)
        parts = []
        for a in actors:
            s = a.at(t)
            if s and s[2] == zone and rng.random() >= miss:
                w = a.what.split(" in ")[0] if " in " in a.what and rng.random() < drop_attr else a.what
                parts.append(f"{w} {s[3]}".strip())
        fid += 1
        text = "; ".join(parts) if parts else EMPTY[fid % 3].format(z=zone)
        r = SIM["zones"][zone]["rect"]; x, y = r[0]+r[2]/2, r[1]+r[3]/2
        tm = {"zone": zone, "lat": round(SIM["origin"][0] - y*1e-5, 5), "lon": round(SIM["origin"][1] + x*1e-5, 5), "alt": 25 if mode != "patrol" else 40, "battery": battery, "mode": mode, "x": x, "y": y}
        f = Frame(fid, t, f"Frame {fid}: {text}", tm, [zone], flight=f"{(t+15*M)//H%24:02d}:00 patrol")
        logs, alerts = agent.step(f); events.append((f, logs, alerts))
    return events
