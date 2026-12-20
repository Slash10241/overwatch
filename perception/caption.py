"""Offline perception, stage 3: VLM captions on keyframes, with and without detector grounding.
usage: caption.py PROJECT_DIR MODEL_DIR"""
import sys, json, time, re, cv2
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
P, M = sys.argv[1:3]; J = json.load(open(f"{P}/app/data/meva.json")); model, proc = load(M)
CL = {"16:16 flight": ("dl/c40.mp4", 58563), "17:16 flight": ("dl/c42.mp4", 62194), "17:19 flight": ("dl/c43.mp4", 62382)}
def ask(prompt, img=None, n=110):
    p = apply_chat_template(proc, model.config, prompt, num_images=1 if img else 0)
    return generate(model, proc, p, image=[img] if img else None, max_tokens=n, temperature=0.0, verbose=False).text.strip()
out, t0 = {}, time.time()
for f in J["frames"]:
    if f["id"] % 20 != 1: continue
    c, b = CL[f["flight"]]; v = cv2.VideoCapture(c); v.set(0, (f["t"]-b)*1000); ok, im = v.read(); cv2.imwrite("k.jpg", cv2.resize(im, (1152, 648), interpolation=cv2.INTER_AREA))
    facts = f["text"].split(": ", 1)[1]
    raw = ask("This is a frame from a security drone. How many people are visible? Reply with one integer only.", "k.jpg", 8) if f["id"] % 40 == 1 else None
    # v1 passed the counts and asked for a description: the model just read the counts back.  v2 asks only for what a detector cannot give.
    cap = ask("This is a frame from a security drone over a campus. Describe the scene for the property owner in one or two plain sentences, under 35 words: how the people are arranged and where, and what they seem to be doing. Do not state any numbers. Do not guess at intent. Only describe what is clearly visible.", "k.jpg", 70)
    out[f["id"]] = {"caption": cap, "vlm_count": raw, "det_count": sum(o["count"] for o in f["objects"] if o["kind"] == "person") + int((re.search(r"(\d+) (?:people|person) outside", f["text"]) or [0, 0])[1])}
    print(f["id"], raw, out[f["id"]]["det_count"], cap, flush=True)
print("sec per keyframe", (time.time()-t0)/len(out))
log = "\n".join(f"{int(k2['t']//3600)}:{int(k2['t']//60%60):02d} {k2['flight']}: {k2['text'].split(': ',1)[1]}" for k2 in J["frames"][::14])
s = ask(f"Detector log from three drone flights over one facility, in time order:\n{log}\n\nWrite ONE sentence (under 40 words) summarising the whole video for the property owner, covering how the crowd changed between the 16:16 flight and the later flights.", None, 90)
print("SUMMARY", s); json.dump({"captions": out, "summary": s}, open("cap.json", "w"), indent=1)
