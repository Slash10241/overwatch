"""Frame index: SQLite, one row per frame and one per object, plus FTS5 over the descriptions."""
import re, sqlite3, threading
from .schema import VEHICLES, hhmm

GROUPS = {"vehicle": sorted(VEHICLES), "pickup": ["truck"], "lorry": ["truck"], "people": ["person"], "guard": ["person"], "fire": ["fire", "smoke"]}

class Index:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False); self.lock = threading.RLock()
        self.db.executescript("""
        CREATE TABLE frames(id INTEGER PRIMARY KEY, t REAL, flight TEXT, zone TEXT, text TEXT, caption TEXT, img TEXT, alt REAL, battery REAL);
        CREATE TABLE objects(frame_id INT, t REAL, kind TEXT, color TEXT, make TEXT, zone TEXT, activity TEXT, attrs TEXT, n INT, entity TEXT, label TEXT);
        CREATE INDEX f_t ON frames(t); CREATE INDEX o_kt ON objects(kind, t); CREATE INDEX o_zt ON objects(zone, t); CREATE INDEX o_f ON objects(frame_id);
        CREATE VIRTUAL TABLE fts USING fts5(body, tokenize='porter');""")

    def add(self, f, obs):
        with self.lock:
            tm = f.telemetry
            self.db.execute("INSERT INTO frames VALUES(?,?,?,?,?,?,?,?,?)", (f.id, f.t, f.flight, tm.get("zone",""), f.text, f.caption, f.img, tm.get("alt"), tm.get("battery")))
            self.db.execute("INSERT INTO fts(rowid, body) VALUES(?,?)", (f.id, " ".join((f.text, f.caption, tm.get("zone","")))))
            self.db.executemany("INSERT INTO objects VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                [(f.id, f.t, o.kind, o.color, o.make, o.zone, o.activity, " ".join(o.attrs), o.count, e.id if e else "", o.label()) for e, o, _ in obs])

    def rows(self, sql, args=()):
        with self.lock:
            c = self.db.execute(sql, args); k = [d[0] for d in c.description]; return [dict(zip(k, r)) for r in c.fetchall()]

    def objects(self, kind=None, color=None, make=None, zone=None, t0=None, t1=None, attr=None, activity=None, limit=5000):
        w, a = ["1=1"], []
        if kind: ks = GROUPS.get(kind, [kind]); w.append(f"kind IN ({','.join('?'*len(ks))})"); a += ks
        for col, v in (("color", color), ("make", make), ("zone", zone), ("activity", activity)):
            if v: w.append(f"{col}=?"); a.append(v)
        if attr: w.append("attrs LIKE ?"); a.append(f"%{attr}%")
        if t0 is not None: w.append("t>=?"); a.append(t0)
        if t1 is not None: w.append("t<=?"); a.append(t1)
        return self.rows(f"SELECT * FROM objects WHERE {' AND '.join(w)} ORDER BY t LIMIT {int(limit)}", a)

    def search(self, q="", kind=None, color=None, zone=None, t0=None, t1=None, limit=200):
        """Frames by free text, object, colour, zone, time or any mix."""
        w, a, j = ["1=1"], [], ""
        words = re.findall(r"[a-z0-9]+", q.lower())
        if words:
            j = " JOIN fts ON fts.rowid=f.id"; w.append("fts MATCH ?"); a.append(" AND ".join(f'"{x}"' for x in words))
        if kind or color:
            s, b = [], []
            if kind: ks = GROUPS.get(kind, [kind]); s.append(f"o.kind IN ({','.join('?'*len(ks))})"); b += ks
            if color: s.append("o.color=?"); b.append(color)
            if zone: s.append("o.zone=?"); b.append(zone)
            w.append(f"f.id IN (SELECT frame_id FROM objects o WHERE {' AND '.join(s)})"); a += b
        elif zone: w.append("(f.zone=? OR f.id IN (SELECT frame_id FROM objects WHERE zone=?))"); a += [zone, zone]
        if t0 is not None: w.append("f.t>=?"); a.append(t0)
        if t1 is not None: w.append("f.t<=?"); a.append(t1)
        r = self.rows(f"SELECT f.* FROM frames f{j} WHERE {' AND '.join(w)} ORDER BY f.t LIMIT {int(limit)}", a)
        for x in r: x["time"] = hhmm(x["t"])
        return r
