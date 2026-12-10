"""Turn the published dataset into flat arrays for training.

Input is the published `v2` parquet: one row per context group, carrying the
context tracks and the positive next track, with no negatives. Negatives are the
trainer's job (see ``train.train``: in-batch sampling with guards), so nothing
here has to know how a negative is chosen.

Run once on the machine that holds the data::

    python -m train.ranker.data.prepare --data-dir data/data/output --prep-dir $SPICA_PREP

The catalogue carries everything a track needs — metadata, the 71 high-level
dims and the 527 lowlevel dims — so one download is all the input there is.

Output: a catalogue pool plus, per split, context/positive arrays. Peak memory is
one row group (~1 GB); the writers are memmapped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .. import config

SPLIT_COLUMNS = [
    "source",
    "ctx",
    "pos",
    "ctx_artist",
    "pos_artist",
    "ctx_year",
    "pos_year",
    "ctx_genres",
    "pos_genres",
    "ctx_len",
    "ctx_ids",
    "pos_id",
]

POOL_COLUMNS = ["id", "source", "artist", "year", "genres"]

# The pipeline's output tree: context/<split>.parquet and features/tracks.parquet.
# This is also the shape the dataset is published in, so there is only one layout.
SPLIT_DIR = config.RAW / "context"
# --unknown-year drop filters each split into a scratch parquet; write_split reads
# from here when it is set.
SPLIT_FILES: dict[str, Path] = {}
TRACKS_FILE = config.RAW / "features" / "tracks.parquet"

# AB low-level vector groups fed alongside the 377 scalars. The harmonic block
# (hpcp/thpcp) was tried first and gave nothing; these are the timbre/spectral
# envelopes, which as raw cosine-to-context are 4-5x chance on their own (the
# 377's own summaries are 1.7x), i.e. the strongest buried signal.
VECTOR_PREFIXES = ("mfcc", "gfcc", "barkbands", "erbbands", "melbands")
VECTOR_DIMS = {"mfcc": 13, "gfcc": 13, "barkbands": 27, "erbbands": 40, "melbands": 40}
VECTOR_SOURCE = Path(os.environ.get(
    "SPICA_AB_VECTORS",
    Path(__file__).resolve().parents[3] / "data" / "data" / "ab" / "lowlevel_vectors.parquet"))


# ---------------------------------------------------------------- text helpers


def norm_artist(text):
    """Mirror the pipeline's ``artist_key``: lowercase, non-alphanumerics to space."""
    s = pc.utf8_lower(text)
    s = pc.replace_substring_regex(s, pattern=r"[^a-z0-9]+", replacement=" ")
    return pc.utf8_trim_whitespace(s)


def norm_genres(text):
    return pc.utf8_trim_whitespace(pc.utf8_lower(text))


def index_into(values, vocab: list[str]) -> np.ndarray:
    """Map strings to vocabulary indices; unknown values become -1."""
    lookup = pc.index_in(values, value_set=pa.array(vocab, pa.string()))
    return lookup.fill_null(-1).to_numpy().astype(np.int64)


# ------------------------------------------------------------- list flattening


def flatten_list(col):
    """``list<T>`` column -> (elements per row, concatenated values)."""
    inner = col.combine_chunks()
    if inner.null_count:
        raise ValueError("unexpected null in list column")
    if not (pa.types.is_list(inner.type) or pa.types.is_large_list(inner.type)):
        return np.ones(len(inner), dtype=np.int64), inner
    return pc.list_value_length(inner).to_numpy().astype(np.int64), inner.flatten()


def flatten_nested(col):
    """``list<list<T>>`` column -> (inner lists per row, inner lists concatenated)."""
    inner = col.combine_chunks()
    if inner.null_count:
        raise ValueError("unexpected null in nested column")
    lists = inner.flatten()
    if not (pa.types.is_list(lists.type) or pa.types.is_large_list(lists.type)):
        raise TypeError(f"expected a nested list column, got {inner.type}")
    return pc.list_value_length(inner).to_numpy().astype(np.int64), lists


def flattened_values(lists) -> pa.Array:
    return lists.flatten()


def slot_indices(lengths: np.ndarray, width: int) -> np.ndarray:
    """Slot each concatenated entry belongs to, laying rows out as width slots."""
    rows = len(lengths)
    starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
    position = np.arange(int(lengths.sum()), dtype=np.int64) - starts
    return np.repeat(np.arange(rows, dtype=np.int64), lengths) * width + position


def scatter_rows(lengths: np.ndarray, values: np.ndarray, width: int) -> np.ndarray:
    """Place per-row concatenated values into a zero-padded [rows, width, ...] array."""
    rows = len(lengths)
    out = np.zeros((rows * width,) + values.shape[1:], dtype=values.dtype)
    out[slot_indices(lengths, width)] = values
    return out.reshape((rows, width) + values.shape[1:])


def list_lengths(lists) -> np.ndarray:
    return pc.list_value_length(lists).to_numpy().astype(np.int64)


def pack_genres(slot_of_track, genres_per_track, indices, slots: int) -> np.ndarray:
    """Pack genre ids into a [slots, GENRE_STRIDE] bitmap with per-slot flags."""
    out = np.zeros((slots, config.GENRE_STRIDE), dtype=np.uint8)
    if len(slot_of_track) != len(genres_per_track):
        raise ValueError("slot and count arrays disagree")
    if int(genres_per_track.sum()) != len(indices):
        raise ValueError("genre index count does not match per-track counts")
    if indices.size == 0:
        return out
    slot = np.repeat(slot_of_track, genres_per_track)
    known = indices >= 0
    dense = np.zeros((slots, config.N_GENRES), dtype=bool)
    dense[slot[known], indices[known]] = True
    out[:, : config.GENRE_BYTES] = np.packbits(dense, axis=1, bitorder="little")
    flags = np.zeros(slots, dtype=np.uint8)
    flags[slot] |= np.uint8(config.GENRE_FLAG_HAS)
    if (~known).any():
        flags[slot[~known]] |= np.uint8(config.GENRE_FLAG_OTHER)
    out[:, config.GENRE_FLAG] = flags
    return out


def genre_ids(values, vocab: list[str]) -> np.ndarray:
    return index_into(norm_genres(values), vocab)


def filter_known_years(src: Path, dst: Path) -> int:
    """Rewrite a split keeping only rows where every year is known."""
    pf = pq.ParquetFile(src)
    writer, kept = None, 0
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i)
        ctx = t.column("ctx_year")
        valid = pc.is_valid(pc.list_flatten(ctx)).to_numpy(zero_copy_only=False)
        parents = pc.list_parent_indices(ctx).to_numpy()
        mask = np.ones(t.num_rows, dtype=bool)
        mask[parents[~valid]] = False
        mask &= pc.is_valid(t.column("pos_year")).to_numpy(zero_copy_only=False)
        t = t.filter(pa.array(mask))
        kept += t.num_rows
        if writer is None:
            writer = pq.ParquetWriter(dst, t.schema)
        writer.write_table(t)
    if writer is not None:
        writer.close()
    return kept


def safe_year(values: np.ndarray) -> np.ndarray:
    y = np.nan_to_num(np.asarray(values, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(y, 0, 9999).astype(np.int16)


# ---------------------------------------------------------------- vocabularies


def _value_counts(values) -> dict[str, int]:
    vc = pc.value_counts(values)
    return dict(zip(vc.field("values").to_pylist(), vc.field("counts").to_pylist()))


def count_vocab(pf: pq.ParquetFile) -> tuple[Counter, Counter]:
    """Artist and genre counts over context and positive tracks only.

    Negatives once counted here too, which let an artist clear the threshold by
    being *sampled* rather than by being played — 10.8k of 21.9k artists in the
    earlier vocabulary existed only that way.
    """
    artists: Counter = Counter()
    genres: Counter = Counter()
    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i, columns=["ctx_artist", "pos_artist", "ctx_genres", "pos_genres"])
        for name in ("ctx_artist", "pos_artist"):
            _, values = flatten_list(t.column(name))
            artists.update(_value_counts(norm_artist(values)))
        _, lists = flatten_nested(t.column("ctx_genres"))
        genres.update(_value_counts(norm_genres(lists.flatten())))
        _, values = flatten_list(t.column("pos_genres"))
        genres.update(_value_counts(norm_genres(values)))
    artists.pop("", None)
    genres.pop("", None)
    return artists, genres


def build_vocab(artist_counts: Counter, genre_counts: Counter, min_artist: int,
                min_genre: int, n_genres: int) -> tuple[list[str], list[str]]:
    artists = [n for n, c in artist_counts.most_common() if c >= min_artist]
    genres = [n for n, c in genre_counts.most_common(n_genres) if c >= min_genre]
    return artists, genres


# ----------------------------------------------------------------------- pool


def write_lowlevel(meta: dict, rows: int) -> None:
    """The catalogue's lowlevel block, one row per pool entry, in file order.

    The catalogue carries lowlevel inline (``ll_`` columns, joined by MBID in
    build_features), so this is a straight column read: no second file, and
    nothing that can be missing.
    """
    names = [n for n in pq.ParquetFile(TRACKS_FILE).schema_arrow.names if n.startswith("ll_")]
    if len(names) != config.LOWLEVEL_DIM:
        raise SystemExit(f"{TRACKS_FILE} has {len(names)} ll_ columns, "
                         f"config expects {config.LOWLEVEL_DIM}")
    t = pq.read_table(TRACKS_FILE, columns=names)
    if t.num_rows != rows:
        raise SystemExit(f"{TRACKS_FILE} has {t.num_rows:,} rows, pool has {rows:,}")

    # Some lowlevel descriptors are undefined for some tracks (NaN) or overflow
    # float32. Replace each with its column mean, so "missing" standardises to 0
    # rather than becoming inf and poisoning the training batch.
    out = np.empty((rows, len(names)), dtype=np.float32)
    undefined = np.zeros(len(names), dtype=np.int64)
    for k, name in enumerate(names):
        vals = np.asarray(t.column(name).to_numpy(zero_copy_only=False), dtype=np.float32)
        finite = np.isfinite(vals)
        undefined[k] = int((~finite).sum())
        if not finite.all():
            vals = np.where(finite, vals, float(vals[finite].mean()) if finite.any() else 0.0)
        out[:, k] = vals

    # A descriptor undefined on almost every track is constant once filled: it
    # cannot teach the model anything, so it is not fed to it. The catalogue
    # keeps the full block; only the prepared array is narrowed.
    keep = (1.0 - undefined / rows) >= config.LOWLEVEL_MIN_FINITE
    out = out[:, keep]
    kept = [n for n, k in zip(names, keep) if k]
    dropped = [n for n, k in zip(names, keep) if not k]

    # Two more kinds of column that cannot teach anything about the music:
    #
    # constant   never varies across the catalogue, so its standardised value is
    #            the same 0 for every track; the std floor would only amplify
    #            rounding noise, and the model learns nothing from it.
    # provenance describes how the file was encoded (bitrate, sample rate, replay
    #            gain). AcousticBrainz features come from crowd submissions in
    #            arbitrary formats, so these encode the submitter's rip and shift
    #            systematically against our own audio. Measured: zeroing them
    #            leaves validation R@1 unchanged to four decimals.
    constant = out.min(axis=0) == out.max(axis=0)
    provenance = np.array([n in config.LOWLEVEL_PROVENANCE for n in kept])
    dead = constant | provenance
    out = out[:, ~dead]
    dropped += [n for n, d in zip(kept, dead) if d]
    kept = [n for n, d in zip(kept, dead) if not d]

    # Degenerate: variation below float32 resolution, so standardising it turns
    # rounding noise into a full-range input. The spectral_decrease derivatives
    # are the case (mean ~1e-9, std ~1e-16).
    degenerate = out.std(axis=0) < config.LOWLEVEL_MIN_STD
    out = out[:, ~degenerate]
    dropped += [n for n, d in zip(kept, degenerate) if d]
    kept = [n for n, d in zip(kept, degenerate) if not d]

    # Bit-identical columns. The extractor writes the same value four times for
    # single-peak descriptors (bpm_histogram_*_peak_*_max/mean/median/min), which
    # is 18 columns holding 6 values. Keeping the first of each group is exact.
    seen, duplicate = {}, np.zeros(len(kept), dtype=bool)
    for k in range(out.shape[1]):
        digest = hashlib.blake2b(out[:, k].tobytes(), digest_size=8).hexdigest()
        if digest in seen:
            duplicate[k] = True
        else:
            seen[digest] = k
    out = out[:, ~duplicate]
    dropped += [n for n, d in zip(kept, duplicate) if d]
    kept = [n for n, d in zip(kept, duplicate) if not d]

    np.save(config.PREP / "pool" / "lowlevel.f32.npy", out)
    meta["lowlevel"] = {"columns": kept, "dropped": dropped,
                        "non_finite": int(undefined.sum()),
                        "constant_or_provenance": int(dead.sum()),
                        "degenerate": int(degenerate.sum()),
                        "duplicate": int(duplicate.sum())}
    print(f"  lowlevel: {len(kept)} of {len(names)} dims kept, {rows:,} tracks, "
          f"{len(dropped)} dropped ({int(dead.sum())} constant/provenance, "
          f"{int(degenerate.sum())} degenerate, {int(duplicate.sum())} duplicate), "
          f"{int(undefined.sum()):,} non-finite values filled", flush=True)


def write_vectors(meta: dict, pool_ids: list[str]) -> None:
    """AB vector groups per pool track, keyed through the source:mbid pool ids.

    Kept in their own array rather than appended to the 377 lowlevel columns:
    the released lowlevel contract stays byte-identical, each group can be
    ablated, and the block is standardised on its own.
    """
    if not VECTOR_SOURCE.exists():
        meta["vectors"] = {"columns": [], "missing": "source absent"}
        print(f"  vectors: source absent ({VECTOR_SOURCE})", flush=True)
        return
    import polars as pl

    cols = [f"{p}_{i:02d}" for p in VECTOR_PREFIXES for i in range(VECTOR_DIMS[p])]
    mbids = [i.split(":", 1)[1] if ":" in i else i for i in pool_ids]
    df = (pl.scan_parquet(VECTOR_SOURCE).select(["mbid", *cols])
          .filter(pl.col("mbid").is_in(mbids)).collect())
    by = {r[0]: r[1:] for r in df.iter_rows()}
    out = np.zeros((len(mbids), len(cols)), dtype=np.float32)
    have = np.zeros(len(mbids), dtype=bool)
    for i, m in enumerate(mbids):
        v = by.get(m)
        if v is not None:
            out[i] = v
            have[i] = True
    # Standardise with statistics from the TRAIN split only, but do it here:
    # the split arrays copy this table, so pool and splits must be identical.
    train_path = SPLIT_FILES.get("train") or SPLIT_DIR / "train.parquet"
    index = {i: k for k, i in enumerate(pool_ids)}
    train_rows = set()
    if Path(train_path).exists():
        tp = pq.ParquetFile(train_path)
        for rg in range(tp.metadata.num_row_groups):
            t = tp.read_row_group(rg, columns=["ctx_ids", "pos_id"])
            _, ctx_vals = flatten_list(t.column("ctx_ids"))
            for i in ctx_vals.to_pylist() + t.column("pos_id").to_pylist():
                k = index.get(i)
                if k is not None:
                    train_rows.add(k)
    rows = np.array(sorted(train_rows), dtype=np.int64)
    rows = rows[have[rows]] if len(rows) else rows
    if len(rows):
        sample = out[rows].astype(np.float64)
        mean, std = sample.mean(0), np.maximum(sample.std(0), 1e-6)
        out = np.clip((out - mean) / std, -10.0, 10.0)
        out[~have] = 0.0
        print(f"  vectors: standardised on {len(rows):,} train tracks", flush=True)
    else:
        mean, std = np.zeros(len(cols)), np.ones(len(cols))
    np.save(config.PREP / "pool" / "vectors.f32.npy", out.astype(np.float32))
    meta["vectors"] = {"columns": cols, "have": int(have.sum()),
                       "mean": mean.tolist(), "std": std.tolist()}
    print(f"  vectors: {len(cols)} dims, {int(have.sum()):,} of {len(mbids):,} tracks have one",
          flush=True)


def write_pool(meta: dict, artists: list[str], genres: list[str], pool_ids: list[str]) -> None:
    path = config.PREP / "pool"
    path.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(TRACKS_FILE)
    ab_names = [n for n in pf.schema_arrow.names if n.startswith("hl_")]
    if len(ab_names) != config.AB_DIM:
        raise ValueError(f"expected {config.AB_DIM} hl_ columns, found {len(ab_names)}")
    meta["ab_names"] = ab_names

    t = pq.read_table(TRACKS_FILE, columns=POOL_COLUMNS + ab_names)
    rows = t.num_rows
    ab = np.empty((rows, config.AB_DIM), dtype=np.float32)
    for j, name in enumerate(ab_names):
        ab[:, j] = t.column(name).to_numpy(zero_copy_only=False)

    artist_ids = index_into(norm_artist(t.column("artist").combine_chunks()), artists) + 1
    year = safe_year(t.column("year").to_numpy(zero_copy_only=False))
    g_lengths, g_values = flatten_list(t.column("genres"))
    genre = pack_genres(np.arange(rows), g_lengths, genre_ids(g_values, genres), rows)
    sources = t.column("source").to_pylist()

    np.save(path / "ab.f32.npy", ab)
    np.save(path / "artist.i32.npy", np.maximum(artist_ids, 0).astype(np.int32))
    np.save(path / "year.i16.npy", year)
    np.save(path / "genre.u8.npy", genre)
    meta["pool"] = {
        "rows": rows,
        "sources": sorted(set(sources)),
        "oov_artist": int((artist_ids <= 0).sum()),
        "missing_year": int((year == 0).sum()),
    }
    (path / "ids.json").write_text(json.dumps(pool_ids))


# ---------------------------------------------------------------------- splits


def write_split(split: str, meta: dict, artists: list[str], genres: list[str],
                pool_ids: list[str]) -> dict:
    src = SPLIT_FILES.get(split) or SPLIT_DIR / f"{split}.parquet"
    pf = pq.ParquetFile(src)
    missing = [c for c in SPLIT_COLUMNS if c not in pf.schema_arrow.names]
    if missing:
        raise SystemExit(f"{split}.parquet is missing {missing}; publish v2 or later")
    n = pf.metadata.num_rows
    out = config.PREP / "splits" / split
    out.mkdir(parents=True, exist_ok=True)

    def mm(name, dtype, shape):
        return np.lib.format.open_memmap(out / name, mode="w+", dtype=dtype, shape=shape)

    arr = {
        "ctx_ab": mm("ctx_ab.f32.npy", np.float32, (n, config.N_CTX, config.AB_DIM)),
        "ctx_artist": mm("ctx_artist.i32.npy", np.int32, (n, config.N_CTX)),
        "ctx_year": mm("ctx_year.i16.npy", np.int16, (n, config.N_CTX)),
        "ctx_genre": mm("ctx_genre.u8.npy", np.uint8, (n, config.N_CTX, config.GENRE_STRIDE)),
        "ctx_len": mm("ctx_len.u8.npy", np.uint8, (n,)),
        "ctx_pool": mm("ctx_pool.i32.npy", np.int32, (n, config.N_CTX)),
        "pos_ab": mm("pos_ab.f32.npy", np.float32, (n, config.AB_DIM)),
        "pos_artist": mm("pos_artist.i32.npy", np.int32, (n,)),
        "pos_year": mm("pos_year.i16.npy", np.int16, (n,)),
        "pos_genre": mm("pos_genre.u8.npy", np.uint8, (n, config.GENRE_STRIDE)),
        "pos_pool": mm("pos_pool.i32.npy", np.int32, (n,)),
        "source": mm("source.u8.npy", np.uint8, (n,)),
    }
    vec_path = config.PREP / "pool" / "vectors.f32.npy"
    pool_vectors = np.load(vec_path, mmap_mode="r") if vec_path.exists() else None
    if pool_vectors is not None:
        width = pool_vectors.shape[1]
        arr["ctx_vectors"] = mm("ctx_vectors.f32.npy", np.float32, (n, config.N_CTX, width))
        arr["pos_vectors"] = mm("pos_vectors.f32.npy", np.float32, (n, width))
    source_names = meta["pool"]["sources"]
    pos = 0
    started = time.time()

    for i in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(i, columns=SPLIT_COLUMNS)
        rows = t.num_rows
        ctx_counts, ctx_lists = flatten_nested(t.column("ctx"))

        ctx_ab = scatter_rows(
            ctx_counts, flattened_values(ctx_lists).to_numpy().reshape(-1, config.AB_DIM),
            config.N_CTX,
        )
        _, pos_values = flatten_list(t.column("pos"))
        pos_ab = pos_values.to_numpy(zero_copy_only=False).reshape(rows, config.AB_DIM)

        a_counts, a_values = flatten_list(t.column("ctx_artist"))
        ctx_artist = scatter_rows(a_counts, index_into(norm_artist(a_values), artists) + 1,
                                  config.N_CTX)
        pos_artist = index_into(norm_artist(t.column("pos_artist").combine_chunks()), artists) + 1

        y_counts, y_values = flatten_list(t.column("ctx_year"))
        ctx_year = scatter_rows(y_counts, safe_year(y_values.to_numpy(zero_copy_only=False)),
                                config.N_CTX)
        pos_year = safe_year(t.column("pos_year").to_numpy())

        _, g_lists = flatten_nested(t.column("ctx_genres"))
        ctx_genre = pack_genres(
            slot_indices(ctx_counts, config.N_CTX), list_lengths(g_lists),
            genre_ids(g_lists.flatten(), genres), rows * config.N_CTX,
        ).reshape(rows, config.N_CTX, config.GENRE_STRIDE)
        pg_counts, pg_values = flatten_list(t.column("pos_genres"))
        pos_genre = pack_genres(np.arange(rows), pg_counts, genre_ids(pg_values, genres), rows)

        _, id_values = flatten_list(t.column("ctx_ids"))
        ctx_pool = scatter_rows(ctx_counts, index_into(id_values, pool_ids), config.N_CTX)
        pos_pool = index_into(t.column("pos_id").combine_chunks(), pool_ids)

        sl = slice(pos, pos + rows)
        arr["ctx_ab"][sl] = ctx_ab
        arr["ctx_artist"][sl] = np.maximum(ctx_artist, 0)
        arr["ctx_year"][sl] = ctx_year
        arr["ctx_genre"][sl] = ctx_genre
        ctx_len = t.column("ctx_len").to_numpy()
        if not np.array_equal(ctx_len, ctx_counts):
            raise ValueError(f"{split}: ctx_len disagrees with ctx")
        arr["ctx_len"][sl] = ctx_len.astype(np.uint8)
        # Padding slots must not look like a real track: pool id 0 is a real
        # recording, so it would be scored as a competitor and masked out of
        # artist negatives. -1 marks "no track here"; ctx_len is authoritative.
        live = np.arange(config.N_CTX)[None, :] < ctx_len[:, None]
        arr["ctx_pool"][sl] = np.where(live & (ctx_pool >= 0), ctx_pool, -1)
        if pool_vectors is not None:
            arr["ctx_vectors"][sl] = pool_vectors[np.maximum(ctx_pool, 0)]
            arr["pos_vectors"][sl] = pool_vectors[np.maximum(pos_pool, 0)]
        arr["pos_ab"][sl] = pos_ab
        arr["pos_artist"][sl] = np.maximum(pos_artist, 0)
        arr["pos_year"][sl] = pos_year
        arr["pos_genre"][sl] = pos_genre
        arr["pos_pool"][sl] = pos_pool
        arr["source"][sl] = np.array(
            [source_names.index(s) for s in t.column("source").to_pylist()], dtype=np.uint8
        )
        pos += rows
        print(f"  {split}: {pos}/{n} rows ({time.time() - started:0.1f}s)", flush=True)

    for m in arr.values():
        m.flush()
    return {
        "rows": n,
        "ctx_len_hist": np.bincount(np.asarray(arr["ctx_len"]), minlength=7).tolist(),
        "missing_pos": int((np.asarray(arr["pos_pool"]) < 0).sum()),
        "source_hist": np.bincount(np.asarray(arr["source"])).tolist(),
    }


# ------------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(config.RAW))
    ap.add_argument("--prep-dir", default=str(config.PREP))
    ap.add_argument("--splits", nargs="+", default=list(config.SPLITS))
    ap.add_argument("--skip-pool", action="store_true")
    ap.add_argument("--min-artist-count", type=int, default=10)
    ap.add_argument("--min-genre-count", type=int, default=20)
    ap.add_argument("--n-genres", type=int, default=config.N_GENRES)
    ap.add_argument("--unknown-year", choices=["flag", "drop"], default="flag",
                    help="unknown years are marked with a flag and a zeroed value "
                         "(default), or the containing rows are dropped")
    args = ap.parse_args()

    global SPLIT_DIR, TRACKS_FILE
    config.RAW = Path(args.data_dir)
    config.PREP = Path(args.prep_dir)
    SPLIT_DIR = config.RAW / "context"
    TRACKS_FILE = config.RAW / "features" / "tracks.parquet"
    config.PREP.mkdir(parents=True, exist_ok=True)

    print("counting vocabularies over train", flush=True)
    artist_counts, genre_counts = count_vocab(pq.ParquetFile(SPLIT_DIR / "train.parquet"))
    artists, genres = build_vocab(
        artist_counts, genre_counts, args.min_artist_count, args.min_genre_count, args.n_genres
    )
    print(f"  artists with >= {args.min_artist_count} plays: {len(artists)}", flush=True)
    print(f"  genres kept: {len(genres)}", flush=True)

    meta: dict = {
        "schema_version": config.SCHEMA_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_artists": len(artists) + 1,
        "n_genres": len(genres),
        "genres": genres,
        "min_artist_count": args.min_artist_count,
        "min_genre_count": args.min_genre_count,
        "n_ctx": config.N_CTX,
    }

    if not args.skip_pool:
        t_ids = pq.read_table(TRACKS_FILE, columns=["id"])
        pool_ids = t_ids.column("id").to_pylist()
        write_pool(meta, artists, genres, pool_ids)
        print(f"pool: {meta['pool']['rows']} tracks", flush=True)
        write_lowlevel(meta, meta['pool']['rows'])
        write_vectors(meta, pool_ids)
    else:
        pool_ids = json.loads((config.PREP / "pool" / "ids.json").read_text())
        old = json.loads((config.PREP / "meta.json").read_text())
        for key in ("pool", "vectors", "lowlevel", "ab_names"):
            if key in old:
                meta[key] = old[key]

    if args.unknown_year == "drop":
        for split in args.splits:
            dst = config.PREP / f"{split}.known_year.parquet"
            kept = filter_known_years(SPLIT_DIR / f"{split}.parquet", dst)
            total = pq.ParquetFile(SPLIT_DIR / f"{split}.parquet").metadata.num_rows
            print(f"  {split}: {kept:,} of {total:,} rows keep every year", flush=True)
            SPLIT_FILES[split] = dst

    for split in args.splits:
        print(f"writing {split}", flush=True)
        meta[split] = write_split(split, meta, artists, genres, pool_ids)
        if split == "train":
            years = np.asarray(np.load(config.PREP / "splits" / "train" / "pos_year.i16.npy"))
            valid = years[years > 0]
            meta["year_mean"] = float(valid.mean())
            meta["year_std"] = float(valid.std()) or 1.0

    lowlevel_path = config.PREP / "pool" / "lowlevel.f32.npy"
    if lowlevel_path.exists():
        ll = np.load(lowlevel_path, mmap_mode="r")
        tr = config.PREP / "splits" / "train"
        ids = np.concatenate([
            np.asarray(np.load(tr / "pos_pool.i32.npy", mmap_mode="r")),
            np.asarray(np.load(tr / "ctx_pool.i32.npy", mmap_mode="r")).ravel(),
        ])
        ids = np.unique(ids[ids >= 0])[::10]
        sample = np.asarray(ll[ids], dtype=np.float64)
        meta["lowlevel_mean"] = sample.mean(0).tolist()
        meta["lowlevel_std"] = np.maximum(sample.std(0), 1e-6).tolist()
        print(f"  lowlevel normalisation over {len(ids):,} train tracks", flush=True)

    (config.PREP / "meta.json").write_text(json.dumps(meta, indent=1))
    (config.PREP / "artists.json").write_text(json.dumps({"artists": artists}))
    print("done", flush=True)


if __name__ == "__main__":
    main()
