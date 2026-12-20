"""Text frame description -> structured objects. Deterministic on purpose: the alert path must not wait on,
or be talked out of an alert by, a language model."""
import re
from .schema import Obj

COLORS = ["dark","dark blue","light blue","dark red","black","white","red","blue","silver","grey","gray","green","yellow","orange","brown","maroon","beige"]
KINDS = [  # (regex, kind); first match wins inside a phrase
 (r"\b(guard|security officer|patrol officer)s?\b", "person"),
 (r"\b(person|people|man|men|woman|women|intruder|individual|pedestrian|worker|staff|technician|driver|courier|child|children|kid|someone|somebody|figure|crowd|group)s?\b", "person"),
 (r"\b(pickup|truck|lorry|f-?150|semi|hgv)s?\b", "truck"),
 (r"\b(van|minivan)s?\b", "van"),
 (r"\b(motorcycle|motorbike|scooter)s?\b", "motorcycle"), (r"\b(bicycle|bike|cyclist)s?\b", "bicycle"),
 (r"\b(bus|coach)(es)?\b", "bus"),
 (r"\b(car|sedan|suv|hatchback|vehicle|jeep)s?\b", "car"),
 (r"\b(flames?|fire|blaze|burning)\b(?! (lane|exit|door|hydrant|extinguisher))", "fire"), (r"\bsmoke\b", "smoke"),
 (r"\b(deer|dog|cat|fox|cow|animal|bird)s?\b", "animal"),
 (r"\b(package|parcel|backpack|bag|box|suitcase)(es|s)?\b", "package"),
]
MAKES = {"ford f-?150":("Ford F150","truck"),"f-?150":("Ford F150","truck"),"ford transit":("Ford Transit","van"),"toyota hilux":("Toyota Hilux","truck"),
 "toyota camry":("Toyota Camry","car"),"toyota":("Toyota",""),"honda civic":("Honda Civic","car"),"honda":("Honda",""),"tesla":("Tesla","car"),"bmw":("BMW","car"),
 "mercedes sprinter":("Mercedes Sprinter","van"),"isuzu":("Isuzu","truck"),"volvo":("Volvo",""),"ford":("Ford","")}
ACTS = [("climbing","climb|scal(e|es|ing)\\b|jumping over"),("forcing entry","breaking in|forcing|prying|cutting|smash|tamper"),
 ("lying on the ground","lying|collapsed|motionless|unconscious|fallen|fell\\b|on the ground"),("fighting","fight|assault|attack"),
 ("running","running|sprint|fleeing|\\bruns\\b"),("loitering","loiter|lingering|hanging around|pacing"),("crawling","crawl|crouch"),
 ("entering","enter(s|ing|ed)?\\b|arriv|pulling in"),("leaving","leav(es|ing)|exit(s|ing)\\b|depart|driving away"),
 ("blocking","block|obstruct"),("unloading","unload|loading\\b(?! dock)"),("carrying","carrying"),
 ("patrolling","patrol"),("standing","standing|waiting|stands\\b"),("walking","walk"),("parked","parked|stationary|idling|stopped"),("driving","driving|moving|passing|rolls")]
ATTRS = ["dark hoodie","grey hoodie","black hoodie","red jacket","blue jacket","dark jacket","hi-vis vest","hi-vis","hard hat","uniform","ski mask","mask","torch","flashlight","crowbar","bolt cutters","backpack","ladder","red shirt","white shirt"]
NUM = {"a":1,"an":1,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10,"twelve":12,"several":4,"dozen":12}
NEG = re.compile(r"\b(no|without( any)?|not a|zero|nobody|empty of)\b[^,.;]*", re.I)

def extract(text: str, zone: str = "", zones: list[str] = ()) -> list[Obj]:
    s = re.sub(r"^\s*frame\s*\d+\s*[:\-]\s*", "", text.strip(), flags=re.I).lower()
    s = NEG.sub("", s)
    parts = re.split(r"[;.]|,| and (?=(?:a|an|one|two|three|four|five|\d+|the)\b)| while | next to | beside | near (?=a\b|an\b)", s)
    out: list[Obj] = []
    for p in parts:
        if not p or not p.strip(): continue
        z = next((q for q in sorted(zones, key=len, reverse=True) if q in p), "")
        if z: p = p.replace(z, " ")             # "car park" is a place, not a car
        p = re.sub(r"engines? running|running engine", "idling", p)
        act = next((a for a, rx in ACTS if re.search(rx, p)), "")
        attrs = []
        for a in ATTRS:
            if re.search(rf"\b{re.escape(a)}\b", p) and not any(a in b for b in attrs): attrs.append(a)
        make, mk = next(((m, k) for rx, (m, k) in MAKES.items() if re.search(rf"\b{rx}\b", p)), ("", ""))
        kind = mk or next((k for rx, k in KINDS if re.search(rx, p)), "")
        if not kind:
            if out and (act or attrs):          # ", climbing the fence" continues the previous object
                out[-1].activity = act or out[-1].activity; out[-1].attrs += [a for a in attrs if a not in out[-1].attrs]
            continue
        if "backpack" in attrs and kind == "package": kind = "package"; attrs = []
        if re.search(r"\b(guard|security officer|patrol officer)s?\b", p): attrs.insert(0, "guard")
        stripped = p
        for a in attrs: stripped = stripped.replace(a, " ")
        color = next((c for c in COLORS if re.search(rf"\b{c}\b", stripped)), "").replace("gray", "grey")
        n = 1
        m = re.search(r"\b(\d{1,3})\s+(?:\w+\s+){0,3}?(?:people|persons|men|women|cars|vans|trucks|vehicles|workers|individuals|kids|children)\b", p)
        if m: n = int(m[1])
        else:
            m = re.search(r"\b(" + "|".join(NUM) + r")\b\s+(?:\w+\s+){0,3}?(?:people|persons|men|women|cars|vans|trucks|vehicles|workers|individuals|kids|children)\b", p)
            if m: n = NUM[m[1]]
            elif re.search(r"\b(crowd|group)\b", p): n = 12 if "crowd" in p else 4
        z = z or zone
        sub = re.search(r"\b(sedan|suv|hatchback|pickup|box truck|minivan|deer|dog|fox|cat)\b", p)
        if kind in ("fire", "smoke"): color = ""
        out.append(Obj(kind=kind, zone=z, color=color if kind != "person" else "", make=make or (sub[1] if sub and kind != "person" else ""), attrs=attrs, activity=act, count=n))
    return out
