"""AcousticBrainz low-level fetch and flattening for scoring.

No audio: features are fetched by MBID, batched and cached in SQLite.
"""

from __future__ import annotations

import json
import sqlite3
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://acousticbrainz.org/api/v1/low-level"
UA = {"User-Agent": "spica-transitions/0.1 (local research)"}
BATCH = 25


def flatten(doc: dict, prefix: str = "") -> dict:
    """Nested AB payload -> flat numeric scalars, '.' nesting as '_'."""
    out = {}
    for key, value in doc.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, name + "_"))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = float(value)
    return out


def fetch(mbids: list[str], cache: Path, workers: int = 8) -> dict[str, dict]:
    cache.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(cache)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS ll (mbid TEXT PRIMARY KEY, payload TEXT)")
    con.commit()
    have = {r[0]: r[1] for r in con.execute("select mbid, payload from ll")}
    todo = [m for m in mbids if m not in have]
    print(f"mbids {len(mbids):,}  cached {len(have):,}  todo {len(todo):,}", flush=True)

    def one(batch: list[str]):
        q = urllib.parse.urlencode({"recording_ids": ";".join(batch)})
        req = urllib.request.Request(f"{API}?{q}", headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode())
        except (OSError, ValueError):
            return {}

    batches = [todo[i : i + BATCH] for i in range(0, len(todo), BATCH)]
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for data in pool.map(one, batches):
            with con:
                for m in data:
                    entry = data[m]
                    payload = json.dumps(entry[min(entry)]) if entry else ""
                    con.execute("insert or replace into ll values (?,?)", (m, payload))
            done += 1
            if done % 25 == 0:
                print(f"  batches {done}/{len(batches)}", flush=True)
    have = {r[0]: r[1] for r in con.execute("select mbid, payload from ll")}
    con.close()
    return {m: json.loads(p) for m, p in have.items() if p}
