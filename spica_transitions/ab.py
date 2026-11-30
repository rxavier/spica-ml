"""AcousticBrainz features: download the three small feature dumps, keep only
the MBIDs used by the KEXP plays, and write a tidy Parquet table.

The full JSON dumps are ~1 TB; the low-level feature CSVs are ~3.3 GB and carry
bpm, key, danceability, onset rate, loudness and dynamic complexity. The
mood/timbre heads are not in these CSVs; they can be fetched later for the
subset of MBIDs from `/api/v1/high-level`.
"""

from __future__ import annotations

import shutil
import tarfile
from pathlib import Path

import httpx
import polars as pl
import zstandard as zstd
from tqdm import tqdm

from . import config, store

RHYTHM_COLS = {
    "bpm": "bpm",
    "bpm_histogram_first_peak_bpm_mean": "bpm_first_mean",
    "bpm_histogram_first_peak_bpm_median": "bpm_first_median",
    "bpm_histogram_second_peak_bpm_mean": "bpm_second_mean",
    "bpm_histogram_second_peak_bpm_median": "bpm_second_median",
    "danceability": "danceability",
    "onset_rate": "onset_rate",
}
TONAL_COLS = {
    "key_key": "key",
    "key_scale": "key_scale",
    "tuning_frequency": "tuning_frequency",
    "tuning_equal_tempered_deviation": "tuning_deviation",
}
LOWLEVEL_COLS = {
    "average_loudness": "avg_loudness",
    "dynamic_complexity": "dyn_complexity",
}


def _download(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 500_000_000:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        with part.open("wb") as fh, tqdm(
            total=total, unit="B", unit_scale=True, desc=target.name
        ) as bar:
            for chunk in response.iter_bytes(1 << 20):
                fh.write(chunk)
                bar.update(len(chunk))
    part.replace(target)


def fetch(force: bool = False) -> None:
    for name, url in config.AB_FILES.items():
        target = config.AB_DIR / f"{name}.tar.zst"
        if force and target.exists():
            target.unlink()
        _download(url, target)


def _extract_csv(tar_path: Path, csv_path: Path) -> None:
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000_000:
        return
    tmp = csv_path.with_suffix(csv_path.suffix + ".part")
    dctx = zstd.ZstdDecompressor()
    with tar_path.open("rb") as raw, dctx.stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                src = tar.extractfile(member)
                if src is None:
                    continue
                with tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, length=1 << 20)
                break
    tmp.replace(csv_path)


def _needed_mbids(conn) -> pl.DataFrame:
    rows = conn.execute(
        "SELECT DISTINCT recording_id FROM plays "
        "WHERE recording_id IS NOT NULL AND recording_id != ''"
    ).fetchall()
    return pl.DataFrame({"mbid": [r[0] for r in rows]})


def _scan(csv_path: Path, needed: pl.LazyFrame) -> pl.DataFrame:
    frame = (
        pl.scan_csv(csv_path, infer_schema_length=10_000,
                    schema_overrides={"mbid": pl.String, "submission_offset": pl.Int64})
        .filter(pl.col("submission_offset") == 0)
        .join(needed, on="mbid", how="semi")
        .collect()
    )
    return frame.unique(subset=["mbid"], keep="first")


def build(conn) -> None:
    needed = _needed_mbids(conn).lazy()
    print(f"needed MBIDs: {needed.collect().height:,}")

    sets = {}
    for name in ("rhythm", "tonal", "lowlevel"):
        tar_path = config.AB_DIR / f"{name}.tar.zst"
        csv_path = config.AB_DIR / f"{name}.csv"
        if not tar_path.exists():
            raise FileNotFoundError(f"{tar_path} missing; run fetch-ab first")
        print(f"extracting {name} ...")
        _extract_csv(tar_path, csv_path)
        print(f"scanning {name} ...")
        sets[name] = _scan(csv_path, needed)

    base = needed.collect()
    rhythm = sets["rhythm"].select(
        ["mbid", *RHYTHM_COLS]
    ).rename({k: v for k, v in RHYTHM_COLS.items()})
    tonal = sets["tonal"].select(["mbid", *TONAL_COLS]).rename(
        {k: v for k, v in TONAL_COLS.items()}
    )
    low = sets["lowlevel"].select(["mbid", *LOWLEVEL_COLS]).rename(
        {k: v for k, v in LOWLEVEL_COLS.items()}
    )

    out = (
        base.unique()
        .join(rhythm, on="mbid", how="left")
        .join(tonal, on="mbid", how="left")
        .join(low, on="mbid", how="left")
    )
    target = config.AB_DIR / "features.parquet"
    out.write_parquet(target)
    covered = out.filter(pl.col("bpm").is_not_null()).height
    print(
        f"wrote {target}: {out.height:,} MBIDs, {covered:,} with bpm "
        f"({100 * covered / max(1, out.height):.1f}%)"
    )
