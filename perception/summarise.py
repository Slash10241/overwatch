"""Offline: one-sentence video summary from the AGENT'S event log.
(v1 summarised raw detector lines and wrongly reported 'minimal activity' after the crowd had only moved zone.)"""
import sys
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
m, p = load(sys.argv[1]); facts = open(sys.argv[2]).read()
q = f"Events logged by a drone security agent over three flights on one afternoon:\n{facts}\nWrite ONE plain sentence, under 35 words, telling the property owner what happened. Write in full, natural English with no abbreviations, arrows or semicolons. Use only these events and keep the times and counts."
print("SUMMARY", generate(m, p, apply_chat_template(p, m.config, q, num_images=0), max_tokens=90, temperature=0.0, verbose=False).text.strip())
