"""Offline perception, stage 1.  Run on a laptop, not on the server.

For every sampled frame of a 4K drone clip:
  1. tile the frame (a person is ~15 px tall at this altitude, so downscaling first loses them)
     and run a VisDrone-trained YOLO11m detector on each tile, then NMS across tiles;
  2. register the frame to one reference image of the site with SIFT + RANSAC, so zones drawn
     once on the reference follow the ground while the camera moves.

usage: detect_register.py CLIP.mp4 REF.jpg DETECTOR.onnx OUT.json [--step 2.0]
"""
import argparse, json, time
import cv2, numpy as np, onnxruntime as ort

NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor"]
TO_KIND = {0: "person", 1: "person", 3: "car", 4: "van", 5: "truck", 8: "bus"}
THR = {"person": 0.30, "car": 0.45, "van": 0.45, "truck": 0.45, "bus": 0.50}
TILE = 1280

def tiles(W, H):
    xs = np.linspace(0, W - TILE, 4).astype(int)
    ys = np.linspace(0, H - TILE, 2).astype(int)
    return [(x, y) for y in ys for x in xs]

class Detector:
    def __init__(self, path):
        self.s = ort.InferenceSession(path, providers=["CoreMLExecutionProvider", "CPUExecutionProvider"])
    def __call__(self, frame):
        H, W = frame.shape[:2]
        B, S, C = [], [], []
        for x0, y0 in tiles(W, H):
            t = frame[y0:y0+TILE, x0:x0+TILE, ::-1].transpose(2, 0, 1)[None].astype("f4") / 255
            o = self.s.run(None, {"images": t})[0][0].T
            c = o[:, 4:].argmax(1); s = o[:, 4:].max(1)
            m = s > 0.25
            b = o[m, :4].copy()
            if len(b) and b.max() <= 1.5: b *= TILE           # export stores normalised boxes
            # drop boxes cut by an inner tile edge; the neighbouring tile sees them whole
            for (cx, cy, w, h), si, ci in zip(b, s[m], c[m]):
                l, t_, r, d = cx-w/2, cy-h/2, cx+w/2, cy+h/2
                if (l < 2 and x0 > 0) or (t_ < 2 and y0 > 0) or (r > TILE-2 and x0+TILE < W) or (d > TILE-2 and y0+TILE < H): continue
                B.append([l+x0, t_+y0, w, h]); S.append(float(si)); C.append(int(ci))
        if not B: return []
        out = []
        keep = cv2.dnn.NMSBoxes(B, S, 0.25, 0.5)
        for i in np.array(keep).flatten():
            k = TO_KIND.get(C[i])
            if k and S[i] >= THR[k]:
                out.append({"kind": k, "box": [round(v) for v in B[i]], "conf": round(S[i], 2)})
        return out

class Registrar:
    """Frame -> reference homography.  Matches against the reference and the latest good keyframes."""
    def __init__(self, ref):
        self.sift = cv2.SIFT_create(6000); self.m = cv2.BFMatcher()
        k, d = self.feat(ref); self.keys = [(k, d, np.eye(3), 1.0)]
    def feat(self, im):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        k, d = self.sift.detectAndCompute(g, None)
        return np.float32([p.pt for p in k]), d
    def match(self, A, B):
        g = [a for a, b in self.m.knnMatch(A[1], B[1], k=2) if a.distance < .75*b.distance]
        if len(g) < 12: return None, 0
        H, inl = cv2.findHomography(A[0][[x.queryIdx for x in g]], B[0][[x.trainIdx for x in g]], cv2.USAC_MAGSAC, 3.0)
        return H, int(inl.sum()) if H is not None else 0
    def __call__(self, im):
        f = self.feat(im); best = (None, 0, 0)
        cands = [self.keys[0]] + self.keys[-4:][::-1]
        for k in cands:
            H, n = self.match(f, k)
            if n * k[3] > best[1] * best[2]: best = (k[2] @ H, n, k[3])
            if k is self.keys[0] and n > 150: break            # direct match to reference: no drift
        H, n, q = best
        self.last = f
        if H is None or n < 40: return None, n
        H = H / H[2, 2]
        self.keys.append((f[0], f[1], H, q if n > 150 and q == 1.0 else q * .9))
        return H, n

if __name__ == "__main__":
    a = argparse.ArgumentParser(); [a.add_argument(x) for x in ("clip", "ref", "onnx", "out")]
    a.add_argument("--step", type=float, default=2.0); a = a.parse_args()
    v = cv2.VideoCapture(a.clip); fps = v.get(5); every = round(fps * a.step)
    det, reg = Detector(a.onnx), Registrar(cv2.imread(a.ref))
    frames, feats, i, t0 = [], [], 0, time.time()
    while v.grab():
        if i % every == 0:
            ok, f = v.retrieve()
            if not ok: break
            small = cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA)
            H, n = reg(small); feats.append(reg.last)
            frames.append({"t": round(i / fps, 2), "inliers": n, "H": None if H is None else H.tolist(), "det": det(f)})
            if len(frames) % 10 == 0: print(len(frames), n, len(frames[-1]["det"]), f"{time.time()-t0:.0f}s", flush=True)
        i += 1
    # backward pass: clips often start on a view the reference never sees; chain back from the first good frame
    nxt = None
    for fr, ft in reversed(list(zip(frames, feats))):
        if fr["H"] is None and nxt is not None:
            H, n = reg.match(ft, nxt)
            if H is not None and n >= 40:
                H = nxt[2] @ H; fr["H"], fr["inliers"], fr["back"] = (H/H[2, 2]).tolist(), n, True
        if fr["H"] is not None: nxt = (ft[0], ft[1], np.array(fr["H"]))
    json.dump({"clip": a.clip.split("/")[-1], "size": [int(v.get(3)), int(v.get(4))], "sec_per_frame": (time.time()-t0)/len(frames), "frames": frames}, open(a.out, "w"))
