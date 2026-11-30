"""Command line for the KEXP transition dataset."""

from __future__ import annotations

import argparse
import asyncio

import polars as pl

from . import ab, ab_corpus, config, deezer, highlevel, isrc, kexp, lb, mb, nts, pairs, store, wfmu


def _stats() -> None:
    conn = store.connect()
    row = conn.execute(
        "SELECT COUNT(*) n, SUM(is_music) music, "
        "SUM(recording_id IS NOT NULL AND recording_id != '') with_mbid, "
        "MIN(airdate) first, MAX(airdate) last FROM plays"
    ).fetchone()
    print(
        f"plays: {row['n']:,}  music: {row['music'] or 0:,}  "
        f"with mbid: {row['with_mbid'] or 0:,}  range: {row['first']} .. {row['last']}"
    )
    feature_path = config.AB_DIR / "features.parquet"
    if feature_path.exists():
        features = pl.read_parquet(feature_path)
        covered = features.filter(pl.col("bpm").is_not_null()).height
        print(f"ab features: {features.height:,} mbid rows, {covered:,} with bpm")
    pairs_path = config.DATA / "pairs.parquet"
    if pairs_path.exists():
        frame = pl.read_parquet(pairs_path)
        print(f"pairs: {frame.height:,}")
        print(frame.group_by("split").agg(pl.len().alias("rows"), pl.col("label").sum().alias("positives")))


def main() -> None:
    parser = argparse.ArgumentParser(prog="spica-transitions")
    sub = parser.add_subparsers(dest="cmd", required=True)

    fetch = sub.add_parser("fetch-kexp", help="fetch KEXP plays into SQLite")
    fetch.add_argument("--start", type=int, default=config.FETCH_START)
    fetch.add_argument("--end", type=int, default=config.FETCH_END)
    fetch.add_argument("--concurrency", type=int, default=config.CONCURRENCY)

    fetch_ab = sub.add_parser("fetch-ab", help="download the AcousticBrainz feature dumps")
    fetch_ab.add_argument("--force", action="store_true")

    sub.add_parser("build-ab", help="filter AB dumps to used MBIDs -> parquet")

    fetch_hl = sub.add_parser("fetch-highlevel", help="fetch AB mood/timbre/voice heads")
    fetch_hl.add_argument("--concurrency", type=int, default=6)
    fetch_hl.add_argument("--limit", type=int, default=None)
    build_pairs = sub.add_parser("build-pairs", help="build transition pairs")
    build_pairs.add_argument("--negatives", type=int, default=4)
    build_pairs.add_argument(
        "--hard-same-show",
        action="store_true",
        help="also add later tracks from the same set as hard negatives",
    )

    train = sub.add_parser("train", help="train and evaluate the LightGBM ranker")
    train.add_argument("--pairs", default=str(config.DATA / "pairs.parquet"))
    train.add_argument("--sample", type=int, default=None)
    train.add_argument("--seed", type=int, default=42)

    sub.add_parser("stats", help="print dataset counts")

    dz = sub.add_parser("ingest-deezer", help="ingest Deezer editorial playlists")
    dz.add_argument("--max-playlists", type=int, default=None)
    dz.add_argument("--interval", type=float, default=0.2)

    dzs = sub.add_parser("search-deezer", help="search and ingest public Deezer playlists")
    dzs.add_argument("--max-playlists", type=int, default=None)
    dzs.add_argument("--max-terms", type=int, default=None)
    dzs.add_argument("--interval", type=float, default=0.2)

    wf_p = sub.add_parser("ingest-wfmu", help="ingest WFMU DJ playlists")
    wf_p.add_argument("--max-playlists", type=int, default=50)
    wf_p.add_argument("--interval", type=float, default=0.2)

    nts_p = sub.add_parser("ingest-nts", help="ingest NTS Radio episode tracklists")
    nts_p.add_argument("--max-episodes", type=int, default=100)
    nts_p.add_argument("--offset", type=int, default=0)
    nts_p.add_argument("--interval", type=float, default=0.15)

    lbp = sub.add_parser("ingest-lb", help="ingest quality-filtered ListenBrainz playlists")
    lbp.add_argument("--max-playlists", type=int, default=3000)
    lbp.add_argument("--max-queries", type=int, default=None)
    lbp.add_argument("--interval", type=float, default=0.12)

    iso = sub.add_parser("resolve-isrc", help="resolve Deezer ISRCs to MBIDs")
    iso.add_argument("--limit", type=int, default=2000)
    iso.add_argument("--interval", type=float, default=1.1)
    sub.add_parser("apply-isrc", help="apply resolved MBIDs to playlist tracks")

    abf = sub.add_parser("ab-corpus-fetch", help="fetch full AB high-level for corpus MBIDs")
    abf.add_argument("--limit", type=int, default=None)
    abf.add_argument("--concurrency", type=int, default=20)
    sub.add_parser("ab-corpus-lowlevel", help="filter AB low-level CSVs to corpus MBIDs")
    sub.add_parser("ab-corpus-full", help="join low-level + full high-level parquet")

    mbi = sub.add_parser("build-mb", help="join MB dump tables into tracklist parquet")
    mbi.add_argument("--limit", type=int, default=None)
    mbi.add_argument("--types", default="dj-mix,mixtape/street")
    mbi.add_argument("--ingest", action="store_true")

    args = parser.parse_args()
    if args.cmd == "fetch-kexp":
        asyncio.run(kexp.fetch(args.start, args.end, args.concurrency))
    elif args.cmd == "fetch-ab":
        ab.fetch(force=args.force)
    elif args.cmd == "build-ab":
        conn = store.connect()
        ab.build(conn)
        conn.close()
    elif args.cmd == "fetch-highlevel":
        asyncio.run(highlevel.fetch(args.concurrency, args.limit))
        conn = store.connect()
        highlevel.build(conn)
        conn.close()
    elif args.cmd == "build-pairs":
        conn = store.connect()
        pairs.build(
            conn, negatives=args.negatives, hard_same_show=args.hard_same_show
        )
        conn.close()
    elif args.cmd == "train":
        from . import train

        train.run(args.pairs, sample=args.sample, seed=args.seed)
    elif args.cmd == "ingest-deezer":
        deezer.run(max_playlists=args.max_playlists, interval=args.interval)
    elif args.cmd == "search-deezer":
        deezer.search(max_playlists=args.max_playlists, max_terms=args.max_terms, interval=args.interval)
    elif args.cmd == "ingest-wfmu":
        wfmu.run(max_playlists=args.max_playlists, interval=args.interval)
    elif args.cmd == "ingest-nts":
        nts.run(max_episodes=args.max_episodes, offset=args.offset, interval=args.interval)
    elif args.cmd == "ingest-lb":
        lb.run(max_playlists=args.max_playlists, interval=args.interval, max_queries=args.max_queries)
    elif args.cmd == "resolve-isrc":
        isrc.resolve(limit=args.limit, interval=args.interval)
    elif args.cmd == "apply-isrc":
        isrc.apply()
    elif args.cmd == "ab-corpus-fetch":
        asyncio.run(ab_corpus.fetch_all(limit=args.limit, concurrency=args.concurrency))
    elif args.cmd == "ab-corpus-lowlevel":
        ab_corpus.build_lowlevel()
    elif args.cmd == "ab-corpus-full":
        ab_corpus.build_full()
    elif args.cmd == "build-mb":
        mb.build()
        if args.ingest:
            mb.ingest(limit=args.limit, types=tuple(t.strip() for t in args.types.split(",") if t.strip()))
    elif args.cmd == "stats":
        _stats()


if __name__ == "__main__":
    main()
