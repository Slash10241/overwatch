"""Offline perception, stage 2: registered detections -> Frame records for the agent, plus web images.
usage: build_scene.py PROJECT_DIR   (expects r40/r42/r43.json and dl/cNN.mp4 in the working directory)"""
import sys, json, os, collections
import cv2, numpy as np
P = sys.argv[1]; sys.path.insert(0, P + "/perception"); from zones import ZONES
CLIPS = [(40, 16*3600+16*60+3, "16:16 flight"), (42, 17*3600+16*60+34, "17:16 flight"), (43, 17*3600+19*60+42, "17:19 flight")]
IMG = f"{P}/app/static/frames"; os.makedirs(IMG, exist_ok=True)
poly = {z: np.float32(p) for z, p in ZONES.items()}
def grid(p):
    x0, y0 = p.min(0); x1, y1 = p.max(0)
    g = [(x, y) for x in np.linspace(x0, x1, 14) for y in np.linspace(y0, y1, 14) if cv2.pointPolygonTest(p, (float(x), float(y)), False) >= 0]
    return np.float32(g)
GR = {z: grid(p) for z, p in poly.items()}
def zone_of(pt, m=6):
    b = max(((cv2.pointPolygonTest(p, (float(pt[0]), float(pt[1])), True), z) for z, p in poly.items())); return b[1] if b[0] >= -m else ""
def proj(H, pts): return cv2.perspectiveTransform(np.float32(pts).reshape(1, -1, 2), np.float64(H))[0]
def colour(im, b):
    x, y, w, h = b; c = im[y+int(.25*h):y+int(.75*h), x+int(.25*w):x+int(.75*w)]
    if c.size == 0: return ""
    h_, s, v = np.median(cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3), 0)
    if s > 85 and v > 45 and (h_ < 9 or h_ > 165): return "red"
    if s > 90 and v > 95 and 95 <= h_ <= 130: return "blue"
    return "dark" if v < 120 else "white" if v > 175 else "grey"
def dedupe(det):
    """Overlapping tiles give some people two boxes that IoU-based NMS keeps. Drop a person box mostly covered by a surer one."""
    out = []
    for d in sorted(det, key=lambda d: -d["conf"]):
        x, y, w, h = d["box"]
        def cov(o):
            X, Y, W_, H_ = o["box"]; i = max(0, min(x+w, X+W_)-max(x, X)) * max(0, min(y+h, Y+H_)-max(y, Y)); return i / min(w*h, W_*H_)
        if d["kind"] == "person" and any(o["kind"] == "person" and cov(o) > .5 for o in out): continue
        out.append(d)
    return out
tracks, recs = [], []
for c, base, fl in CLIPS:
    J = json.load(open(f"r{c}.json")); v = cv2.VideoCapture(f"dl/c{c}.mp4"); W, Hh = J["size"]; n = len(J["frames"])
    i = 0; want = {round(f["t"]*v.get(5)): k for k, f in enumerate(J["frames"])}
    while v.grab():
        if i in want:
            f = J["frames"][want[i]]; f["det"] = dedupe(f["det"]); ok, im = v.retrieve(); fid = len(recs) + 1
            cv2.imwrite(f"{IMG}/{fid:03d}.webp", cv2.resize(im, (1120, 630), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_WEBP_QUALITY, 62])
            r = {"id": fid, "t": base + f["t"], "flight": fl, "img": f"/static/frames/{fid:03d}.webp", "visible": [], "people": collections.Counter(), "boxes": [], "veh": [], "H": f["H"], "out": 0}
            if f["H"]:
                H = np.array(f["H"]) @ np.diag([1280/W, 720/Hh, 1]); Hi = np.linalg.inv(H)
                inside = lambda q: (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < Hh)
                r["visible"] = [z for z, g in GR.items() if inside(proj(Hi, g)).mean() >= .6]; r["Hi"] = Hi
                ce = proj(H, [[W/2, Hh/2], [W/2+200, Hh/2]]); r["look"] = ce[0].round().tolist(); r["scale"] = float(np.linalg.norm(ce[1]-ce[0]) / 200 * W/1280)
            # vehicles: remove leftover registration drift by voting for the shift that best lines up with known tracks
            off, vp = np.zeros(2), []
            if f["H"]:
                vp = [p for p in proj(H, [[d["box"][0]+d["box"][2]/2, d["box"][1]+d["box"][3]/2] for d in f["det"] if d["kind"] != "person"] or [[-999, -999]]) if zone_of(p)]
                tp = np.array([t["pt"] for t in tracks]) if tracks else np.zeros((0, 2))
                if len(vp) >= 3 and len(tp) >= 3:
                    sc = lambda o: sum(np.linalg.norm(tp - (p+o), axis=1).min() < 6 for p in vp) - .01*np.linalg.norm(o)
                    off = max([np.zeros(2)] + [t-p for p in vp for t in tp if np.linalg.norm(t-p) < 35], key=sc)
            used = set()
            for d in f["det"]:
                x, y, w, h = d["box"]; nb = [round(x/W, 4), round(y/Hh, 4), round(w/W, 4), round(h/Hh, 4)]; z = ""
                if f["H"]:
                    pt = proj(H, [[x+w/2, y+h if d["kind"] == "person" else y+h/2]])[0]; z = zone_of(pt)
                if d["kind"] == "person": r["people"][z] += 1
                elif z in ("car park", "perimeter road", "entrance drive", "main entrance"):
                    pt = pt + off
                    best = min((t for t in tracks if id(t) not in used), key=lambda t: np.linalg.norm(t["pt"]-pt), default=None); col = colour(im, (x, y, w, h))
                    if best is None or np.linalg.norm(best["pt"]-pt) > 11: best = {"pt": pt, "n": 0, "kinds": collections.Counter(), "cols": collections.Counter(), "zones": collections.Counter()}; tracks.append(best)
                    best["pt"] = .8*best["pt"] + .2*pt; best["n"] += 1; used.add(id(best)); best["last"] = fid; best["kinds"][d["kind"]] += 1; best["cols"][col] += 1; best["zones"][z] += 1
                    r["veh"].append((best, nb, d["conf"]))
                r["boxes"].append([d["kind"][0], *nb, z])
            recs.append(r)
        i += 1
    print(c, len(recs), len(tracks), flush=True)
keep = [t for t in tracks if t["n"] >= 12]
for k, t in enumerate(keep, 1): t["id"] = f"V{k}"
frames = []
first = {}
for r in recs:
    first.setdefault(r["flight"], r["t"]); objs, parts, inv = [], [], []
    for z, n in sorted(r["people"].items(), key=lambda x: -x[1]):
        if z: objs.append({"kind": "person", "zone": z, "count": n}); 
        if z: objs[-1]["track"] = "group"
        parts.append(f"{n} {'people' if n > 1 else 'person'} " + (f"at {z}" if z else "outside the mapped zones"))
    vz = collections.Counter()
    for t, nb, conf in r["veh"]:
        if "id" in t: 
            z = t["zones"].most_common(1)[0][0]; objs.append({"kind": t["kinds"].most_common(1)[0][0], "zone": z, "color": t["cols"].most_common(1)[0][0], "track": t["id"], "box": nb, "conf": conf, "activity": "parked"}); vz[z] += 1
    parts += [f"{n} parked vehicle{'s' if n > 1 else ''} at {z}" for z, n in vz.most_common()]
    if "Hi" in r:
        for t in keep:
            q = proj(r["Hi"], [t["pt"]])[0]
            if 60 < q[0] < W-60 and 60 < q[1] < Hh-60: inv.append(t["id"])
    sc = r.get("scale", 1)
    frames.append({"id": r["id"], "t": round(r["t"], 1), "flight": r["flight"], "img": r["img"], "visible": r["visible"], "objects": objs, "boxes": r["boxes"],
        "telemetry": {"zone": (r["visible"] or [""])[0], "look": r.get("look"), "alt": round(60*sc), "battery": round(96 - (r["t"]-first[r["flight"]])*.11), "mode": "patrol", "in_view": inv},
        "text": f"Frame {r['id']}: " + ("; ".join(parts) or "no people or vehicles detected")})
json.dump({"frames": frames, "source": "MEVA UAV drop 01 (2018-03-13), Kitware Inc. / IARPA, CC BY 4.0"}, open(f"{P}/app/data/meva.json", "w"))
print("tracks", len(tracks), "kept", len(keep), collections.Counter(t["cols"].most_common(1)[0][0] for t in keep), "registered", sum(bool(r["H"]) for r in recs), "/", len(recs))
