"""Append the radio sources to the assembled dataset.

`build_dataset` reads the KEXP SQLite and the Deezer export, and those sources
were deleted once the dataset was assembled, so radio joins at this stage
instead: the assembled tracks and transitions are read back, the radio rows are
appended, and the downstream stages (fill_years -> build_features) run as usual.
Each source's plays already carry their resolved `mbid` — resolution happens in
the source builds (see `data/transitions/sources/resolve.py`) — so this stage
only carries it through.

A programme is already a human sequence, but only adjacent plays with a small gap
are genuinely consecutive, so a run breaks wherever the gap is missing or outside
the station's window:

    bbc*   [-2, 120] s   silence between the end of one track and the next start
    wxyc   [0, 480] s    interval between starts (the API has no durations)
    wmbr   [0, 1800] s   interval between starts; long prog/psych tracks are normal

Idempotent: any existing radio rows are dropped before appending.

Memory: the ordered plays are spilled by DuckDB to a temp parquet and read
back in Polars batches, so the 35M-row join is never held in memory at once;
new transitions are written to parquet parts rather than held as a list of
dicts. Only the new track catalogue is kept in memory, because `genres_for` is
a Python lookup.
"""

from __future__ import annotations

from itertools import groupby

import polars as pl

from data.common import config
from data.common.helpers import clear_caches, genres_for, k

OUT = config.DATASET
GAP = {
    "bbc6": (-2, 120),
    "bbc1": (-2, 120),
    "bbc2": (-2, 120),
    "bbc1xtra": (-2, 120),
    "bbcasian": (-2, 120),
    "wxyc": (0, 480),
    "abc": (-2, 120),
    "abcdoublej": (-2, 120),
    "nts": (-120, 300),
    # WMBR has no durations: gap is start-to-start and long prog/psych
    # tracks are normal, so the window is wider than WXYC's.
    "wmbr": (0, 1800),
    # Cadence reports start and end per song, so the gap is BBC-style silence.
    "wbgo": (-2, 120),
    "jazz24": (-2, 120),
    "kutx": (-2, 120),
    "wyep": (-2, 120),
    "wrti": (-2, 120),
    "wemu": (-2, 120),
    # the twelve channels found by the homepage sweep (Cadence, so silence-based);
    # a station missing from GAP is kept from the previous build *and* re-added
    # from its plays, which duplicates it on every merge
    "wshu": (-2, 120),
    "wcrb": (-2, 120),
    "wmht": (-2, 120),
    "krcb": (-2, 120),
    "wqcs": (-2, 120),
    "wwfm": (-2, 120),
    "wwfm2": (-2, 120),
    "ksut": (-2, 120),
    "wosu": (-2, 120),
    "weaa": (-2, 120),
    "kpr": (-2, 120),
    "wdet": (-2, 120),
    "thenorth": (-2, 120),
    "kpbs": (-2, 120),
    "wuft": (-2, 120),
    "wysu": (-2, 120),
    "wysu2": (-2, 120),
    "wrti2": (-2, 120),
    "kbia": (-2, 120),
    "kbia2": (-2, 120),
    # bff.fm and SRF publish start times only, so these are start-to-start.
    "bffm": (0, 900),
    "srf3": (0, 900),
    "virus": (0, 900),
    "srf1": (0, 900),
    # KSDS publishes a minute clock and no durations, like the Spinitron stations.
    "ksds": (0, 600),
    # Spinitron has no durations: start-to-start, minute resolution, and the
    # measured repertoire (bop, blues, world) runs long, so the window is wide.
    # A station must be listed here when its crawl succeeds; `run` warns about
    # any station in the plays that falls through to the default window.
    **{
        s: (0, 600)
        for s in (
            "wqsv",
            "wevl",
            "kuaa",
            "wdcb",
            "kcsm",
            "kbem",
            "kkup",
            "kpoo",
            "ktuh",
            "wzrd",
            "kuyi",
            "ksvr",
            "kzum",
            "weci",
        )
    },
    # WFMU offsets are into the archive MP3, so gaps are real; the window has
    # to admit long avant/ambient tracks but cut DJ talk between them.
    "wfmu": (0, 900),
    # WREK publishes minute start times only; measured strict yield peaks with
    # a 0-900 s start-to-start window (97.5% of gaps pass; long freeform tracks).
    "wrek": (0, 900),
    # Confessor (WPFW / WSLR) logs minute clock times, no durations; measured
    # strict yield was 6.03/100 at 0-600 s (and 9.40 for WSLR alone).
    "wpfw": (0, 600),
    "wslr": (0, 600),
    # WUVT publishes exact start timestamps (start-to-start, no durations);
    # the measured window peaks around 0-900 s (11.9 usable per 100 plays).
    "wuvt": (0, 900),
    # Echoes publishes half-hour programme offsets; strict yield measured
    # 9.24/100 at 0-600 and 9.41/100 at 0-900.
    "echoes": (0, 900),
    # Hearts of Space publishes start positions + durations, giving a true
    # silence gap; measured 12.07/100 at the BBC-style (-2, 120) window.
    "hos": (-2, 120),
}
# Sources that have been measured and rejected. They are excluded from the plays
# as they are read (so nothing new is built) and from the "kept" rows (so
# whatever an earlier build wrote is purged). Taking a station out of GAP alone
# would keep its old rows.
EXCLUDED = (
    "srp2",  # Sveriges Radio P2: 0.29/100, Swedish titles do not resolve
    "wshu",  # 0.16/100
    "wqcs",  # 0.04/100
    "wwfm2",  # classical: performer+instrument strings do not resolve
    "wosu",  # classical
    "wcrb",  # classical
    "wmht",  # classical
    "kpbs",  # 0.00/100 (classical service)
    "wuft",  # 0.01/100
    "wysu",  # 0.00/100
    "wysu2",  # 0.39/100
    "wrti2",  # 0.00/100 (WRTI's classical channel)
    "kbia",  # 0.00/100
    "musikwelle",  # 0.01/100 (folk/schlager: no AB coverage)
    # KBIA's second channel is nothing but the syndicated World Cafe, which four
    # other stations already carry; a fifth copy adds no repertoire
    "kbia2",
    # editorial playlist ordering rather than human/DJ sequencing
    "deezer",
    # single syndicated programme, not a human-sequenced show archive
    "jazz24",
)
PLAYS = [
    config.BBC_DIR / "plays.parquet",
    config.WXYC_DIR / "plays.parquet",
    config.ABC_DIR / "plays.parquet",
    config.DATA / "nts" / "plays.parquet",
    config.WMBR_DIR / "plays.parquet",
    config.CADENCE_DIR / "plays.parquet",
    config.SPINITRON_DIR / "plays.parquet",
    config.KSDS_DIR / "plays.parquet",
    config.BFFM_DIR / "plays.parquet",
    config.SRG_DIR / "plays.parquet",
    config.WFMU_DIR / "plays.parquet",
    config.WREK_DIR / "plays.parquet",
    config.CONFESSOR_DIR / "plays.parquet",
    config.WUVT_DIR / "plays.parquet",
    config.ECHOES_DIR / "plays.parquet",
    config.HOS_DIR / "plays.parquet",
]

COLS = (
    "station",
    "airdate",
    "pid",
    "position",
    "gap_next",
    "artist",
    "title",
    "release_year",
    "isrc",
    "artist_mbid",
    # resolution happens in each source's build now, so the MBID travels with
    # the play and the merge only carries it through
    "mbid",
)


def _is_placeholder(r: dict) -> bool:
    return (r.get("artist") or "").strip().lower() == "unknown artist" and (
        r.get("title") or ""
    ).strip().lower() == "unknown track"


def runs(rows: list[dict], station: str) -> list[list[dict]]:
    lo, hi = GAP.get(station, (-2, 120))
    out, cur = [], []
    for r in rows:
        if _is_placeholder(r):
            if cur:
                out.append(cur)
                cur = []
            continue
        if cur:
            gap = cur[-1]["gap_next"]
            if gap is None or not (lo <= gap <= hi):
                out.append(cur)
                cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def connect(memory_limit: str = "2GB", threads: int = 2):
    import duckdb

    config.TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{memory_limit}'")
    con.execute(f"SET threads={threads}")
    con.execute(f"SET temp_directory='{config.TMP / 'duckdb_merge'}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def run(memory_limit: str = "2GB", threads: int = 2) -> None:
    available = [str(p) for p in PLAYS if p.exists()]
    con = connect(memory_limit, threads)

    stations = {
        r[0]
        for r in con.execute(
            f"SELECT DISTINCT station FROM read_parquet([{', '.join(repr(p) for p in available)}], "
            "union_by_name=true)"
        ).fetchall()
    }
    unknown = sorted(stations - set(GAP) - set(EXCLUDED))
    if unknown:
        # A station that is not listed here is kept from the previous output *and*
        # rebuilt from its plays, so each merge duplicates it (thenorth reached
        # 986% of its play count before this was made fatal). Refuse to run.
        raise SystemExit(
            f"stations with no gap window: {', '.join(unknown)} — add them to GAP or EXCLUDED"
        )

    excluded = ", ".join(repr(x) for x in EXCLUDED)
    ordered = config.TMP / "merge_radio_ordered.parquet"
    con.execute(f"""
      COPY (
        SELECT {", ".join(COLS)} FROM read_parquet(
          [{", ".join(repr(p) for p in available)}], union_by_name=true)
        WHERE station NOT IN ({excluded})
        ORDER BY station, airdate, pid, position
      ) TO '{ordered}' (FORMAT PARQUET)""")
    con.close()

    # Only the distinct ids are held in memory: the rows themselves go out to
    # parquet parts as they are found, because a dict of full track dicts is a
    # few gigabytes at this scale while a set of keys is a few hundred MB.
    seen_ids: set[str] = set()
    track_buf: list[dict] = []
    track_parts: list = []
    trans_buf: list[dict] = []
    trans_parts: list = []
    seq_count = 0

    def write_tracks():
        nonlocal track_buf
        if not track_buf:
            return
        part = OUT / f"new-tracks-{len(track_parts):04d}.parquet"
        pl.DataFrame(track_buf, infer_schema_length=None).write_parquet(part)
        track_parts.append(part)
        track_buf = []

    def add_track(station: str, r: dict, key: str) -> None:
        if key in seen_ids:
            return
        seen_ids.add(key)
        genres, how = genres_for(r["artist"], None, r.get("artist_mbid"))
        track_buf.append(
            {
                "id": key,
                "source": station,
                "artist": r["artist"],
                "title": r["title"],
                "album": None,
                "year": r.get("release_year"),
                "mbid": r.get("mbid"),
                "isrc": r.get("isrc"),
                "genres": genres,
                "genre_source": how,
            }
        )
        if len(track_buf) >= 50_000:
            write_tracks()

    def write_trans():
        nonlocal trans_buf
        if not trans_buf:
            return
        part = OUT / f"new-trans-{len(trans_parts):04d}.parquet"
        pl.DataFrame(trans_buf, infer_schema_length=None).write_parquet(part)
        trans_parts.append(part)
        trans_buf = []

    def process(rows: list[dict]):
        nonlocal seq_count
        if not rows:
            return
        station = rows[0]["station"]
        for run_no, chunk in enumerate(runs(rows, station)):
            if len(chunk) < 2:
                continue
            seq_count += 1
            seqid = f"{station}:{chunk[0]['airdate']}:{chunk[0]['pid']}:{run_no}"
            ids = []
            for r in chunk:
                key = f"{station}:{k(r['artist'])}:{k(r['title'])}"
                ids.append(key)
                add_track(station, r, key)
            for i in range(1, len(chunk)):
                a, b = chunk[i - 1], chunk[i]
                trans_buf.append(
                    {
                        "source": station,
                        "sequence_id": seqid,
                        "position": i,
                        "prev_id": ids[i - 1],
                        "next_id": ids[i],
                        "same_artist": k(a["artist"]) == k(b["artist"]),
                    }
                )
            if len(trans_buf) >= 200_000:
                write_trans()

    # stream in play order; only a batch plus the trailing partial airing is held
    pending: list[dict] = []
    for batch in pl.scan_parquet(ordered).select(COLS).collect_batches(chunk_size=100_000):
        pending.extend(batch.iter_rows(named=True))
        last = (pending[-1]["station"], pending[-1]["airdate"], pending[-1]["pid"])
        cut = len(pending)
        while (
            cut > 0
            and (pending[cut - 1]["station"], pending[cut - 1]["airdate"], pending[cut - 1]["pid"])
            == last
        ):
            cut -= 1
        for _, grp in groupby(pending[:cut], key=lambda r: (r["station"], r["airdate"], r["pid"])):
            process(list(grp))
        pending = pending[cut:]
    process(pending)
    write_trans()
    ordered.unlink()

    write_tracks()
    print(f"radio: {seq_count:,} sequences, {len(seen_ids):,} distinct tracks", flush=True)
    seen_ids.clear()
    clear_caches()
    import gc

    gc.collect()

    # keep the sources that are not rebuilt from plays (kexp/deezer)
    gap_list = ", ".join(repr(s) for s in (*GAP, *EXCLUDED))
    con = connect(memory_limit, threads)
    kept_tracks = OUT / "kept-tracks.parquet"
    kept_trans = OUT / "kept-trans.parquet"
    con.execute(f"""COPY (SELECT * FROM read_parquet('{OUT / "tracks.parquet"}')
                    WHERE source NOT IN ({gap_list})) TO '{kept_tracks}' (FORMAT PARQUET)""")
    con.execute(f"""COPY (SELECT * FROM read_parquet('{OUT / "transitions.parquet"}')
                    WHERE source NOT IN ({gap_list})) TO '{kept_trans}' (FORMAT PARQUET)""")
    con.close()

    # union by name in DuckDB: the kept and new parts can differ in column set
    con = connect(memory_limit, threads)
    for parts, out in (
        ([kept_tracks, *track_parts], OUT / "tracks.parquet"),
        ([kept_trans, *trans_parts], OUT / "transitions.parquet"),
    ):
        files = ", ".join(repr(str(p)) for p in parts)
        con.execute(f"""COPY (SELECT * FROM read_parquet([{files}], union_by_name=true))
                        TO '{out}' (FORMAT PARQUET)""")
    con.close()
    for p in [kept_tracks, kept_trans, *track_parts, *trans_parts]:
        p.unlink()

    con = connect(memory_limit, threads)
    tracks = con.execute(
        f"""SELECT source, count(*) AS n FROM read_parquet('{OUT / "tracks.parquet"}')
            GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    trans = con.execute(
        f"""SELECT source, count(*) AS n FROM read_parquet('{OUT / "transitions.parquet"}')
            GROUP BY 1 ORDER BY 1"""
    ).fetchall()
    con.close()
    print(
        f"assembled: tracks {sum(n for _, n in tracks):,} | transitions {sum(n for _, n in trans):,}"
    )
    print("tracks by source", tracks, flush=True)
    print("transitions by source", trans, flush=True)


if __name__ == "__main__":
    run()
