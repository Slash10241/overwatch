"""Property definitions: zones, map geometry and policy."""
SIM = {
 "adjacent": {"main gate": ["driveway","east fence","car park"], "driveway": ["main gate","car park","garage"], "car park": ["driveway","garage"],
   "garage": ["loading dock","car park","east fence"], "loading dock": ["warehouse","garage","east fence"], "warehouse": ["loading dock","east fence"], "east fence": ["warehouse","main gate","loading dock"]},
 "name": "Ridgeline Depot (simulated)", "origin": [18.5204, 73.8567], "quiet": [22, 6],
 "zones": {   # rect on a 1000x600 map: x,y,w,h
  "main gate":      {"rect": [40, 250, 120, 110], "level": "public",     "no_stop": False},
  "driveway":       {"rect": [180, 250, 250, 110], "level": "public",    "no_stop": True},
  "car park":       {"rect": [180, 400, 250, 150], "level": "public",    "no_stop": False},
  "garage":         {"rect": [460, 400, 200, 150], "level": "restricted","no_stop": False},
  "loading dock":   {"rect": [460, 220, 200, 140], "level": "restricted","no_stop": False},
  "warehouse":      {"rect": [460, 50, 300, 140], "level": "restricted", "no_stop": False},
  "east fence":     {"rect": [840, 50, 110, 500], "level": "restricted", "no_stop": True},
 },
}
MEVA = {
 "name": "MUTC facility (real drone footage)", "origin": [39.05, -85.53], "quiet": [22, 6],
 "zones": {z: {"level": "public", "no_stop": False} for z in ("main entrance","entrance drive","car park","perimeter road","central lawn","east path")},
}
