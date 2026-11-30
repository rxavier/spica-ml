"""Build transition pairs from KEXP plays, with AcousticBrainz features.

A positive is the track a KEXP DJ actually played next within a show segment.
The default negatives are other tracks the station played the *same month* but
in a different show and by a different artist: same rotation, same era, same
genre space, not chosen next. That is a much better match for the candidate
distribution at inference than a whole-window random track, and it stops the
model learning "2012 vs 2026" instead of transition quality.

`--hard-same-show` optionally adds later tracks from the same segment. They are
plausible transitions too, so they are a noisy hard contrast; the default is off.

Pairs carry numeric deltas for a LightGBM ranker and serialized anchor/candidate
text for a pretrained cross-encoder reranker.

The split is temporal: 2020-2021 train, 2022 test. AcousticBrainz froze in
mid-2022, so the test slice also measures the recency gap.
"""

from __future__ import annotations

import math

import polars as pl

from . import config

MAJOR = {"B": 1, "F#": 2, "Gb": 2, "Db": 3, "C#": 3, "Ab": 4, "G#": 4, "Eb": 5,
         "D#": 5, "Bb": 6, "A#": 6, "F": 7, "C": 8, "G": 9, "D": 10, "A": 11, "E": 12}
MINOR = {"Ab": 1, "G#": 1, "Eb": 2, "D#": 2, "Bb": 3, "A#": 3, "F": 4, "C": 5,
         "G": 6, "D": 7, "A": 8, "E": 9, "B": 10, "F#": 11, "Gb": 11, "Db": 12, "C#": 12}


def _camelot_table() -> pl.DataFrame:
    rows = [{"key": k, "key_scale": "major", "camelot": v} for k, v in MAJOR.items()]
    rows += [{"key": k, "key_scale": "minor", "camelot": v} for k, v in MINOR.items()]
    return pl.DataFrame(rows).unique(subset=["key", "key_scale"])


def _text(prefix: str) -> pl.Expr:
    album = pl.when(
        pl.col(f"{prefix}_album").is_not_null() & (pl.col(f"{prefix}_album") != "")
    ).then(pl.lit(" [") + pl.col(f"{prefix}_album") + pl.lit("]")).otherwise(pl.lit(""))
    year = pl.when(pl.col(f"{prefix}_year").is_not_null()).then(
        pl.lit(" (") + pl.col(f"{prefix}_year").cast(pl.String) + pl.lit(")")
    ).otherwise(pl.lit(""))
    return (
        pl.col(f"{prefix}_artist").fill_null("")
        + pl.lit(" — ")
        + pl.col(f"{prefix}_title").fill_null("")
        + album
        + year
        + pl.lit(" · ")
        + pl.col(f"{prefix}_bpm").round(1).cast(pl.String)
        + pl.lit(" bpm · ")
        + pl.col(f"{prefix}_key").fill_null("")
        + pl.lit(" ")
        + pl.col(f"{prefix}_key_scale").fill_null("")
    )


def _load_plays(conn) -> pl.DataFrame:
    frame = pl.read_database(
        """
        SELECT id, airdate, airdate_ts, show_id, song, artist, album,
               recording_id, release_date
        FROM plays
        WHERE is_music = 1 AND recording_id IS NOT NULL AND recording_id != ''
        """,
        conn,
    )
    frame = frame.with_columns(
        pl.from_epoch(pl.col("airdate_ts").cast(pl.Int64), time_unit="s")
        .dt.replace_time_zone(None)
        .alias("dt")
    )
    frame = frame.filter(
        (pl.col("dt") >= pl.datetime(2020, 1, 1))
        & (pl.col("dt") < pl.datetime(2023, 1, 1))
    )
    return frame.with_columns(
        pl.col("release_date").str.slice(0, 4).cast(pl.Int32, strict=False).alias("year"),
        pl.col("artist")
        .str.to_lowercase()
        .str.replace_all(r"[^a-z0-9]+", " ")
        .str.strip_chars()
        .alias("artist_key"),
    )


def _anchor_cols(k: int, has_hl: bool) -> list[pl.Expr]:
    cols = [
        pl.col("recording_id").alias("anchor_id"),
        pl.col("artist").alias("a_artist"),
        pl.col("song").alias("a_title"),
        pl.col("album").alias("a_album"),
        pl.col("year").alias("a_year"),
        pl.col("dt").alias("a_dt"),
        pl.col("show_id"),
        pl.col("bpm").alias("a_bpm"),
        pl.col("key").alias("a_key"),
        pl.col("key_scale").alias("a_key_scale"),
        pl.col("danceability").alias("a_danceability"),
        pl.col("onset_rate").alias("a_onset_rate"),
        pl.col("dyn_complexity").alias("a_dyn"),
        pl.col("avg_loudness").alias("a_loudness"),
        pl.col("artist_key").alias("a_artist_key"),
    ]
    if has_hl:
        cols += [
            pl.col("energy").alias("a_energy"),
            pl.col("mood_aggressive").alias("a_mood_aggressive"),
            pl.col("mood_happy").alias("a_mood_happy"),
            pl.col("mood_sad").alias("a_mood_sad"),
            pl.col("mood_relaxed").alias("a_mood_relaxed"),
            pl.col("mood_party").alias("a_mood_party"),
            pl.col("mood_acoustic").alias("a_mood_acoustic"),
            pl.col("mood_electronic").alias("a_mood_electronic"),
            pl.col("hl_danceability").alias("a_hl_danceability"),
            pl.col("timbre").alias("a_timbre"),
            pl.col("instrumental").alias("a_instrumental"),
        ]
    cols.append(pl.col(f"cand{k}").alias("candidate_id"))
    return cols


def _same_month_negatives(
    positives: pl.DataFrame, plays: pl.DataFrame, k: int, seed: int = 7
) -> pl.DataFrame:
    """Other-show, different-artist tracks from the anchor's own month.

    Sampling is per anchor from a shuffled month pool via a deterministic hash,
    so no cross join. Oversampled and capped to `k` per pair after filtering
    the anchor, the true next track, the same show and the same artist.
    """
    pool = (
        plays.select(["recording_id", "show_id", "artist_key", "dt"])
        .with_columns(pl.col("dt").dt.truncate("1mo").alias("month"))
        .sample(fraction=1.0, shuffle=True, seed=seed)
        .with_columns(
            (pl.col("recording_id").cum_count().over("month") - 1).alias("pidx")
        )
    )
    counts = (
        pool.group_by("month")
        .len()
        .rename({"len": "pcount"})
        .with_columns(pl.col("pcount").cast(pl.Int64))
    )
    anchors = (
        positives.select(
            pl.col("pair_id"),
            pl.col("anchor_id"),
            pl.col("show_id"),
            pl.col("a_artist_key"),
            pl.col("a_dt"),
            pl.col("candidate_id").alias("true_next"),
        )
        .with_columns(pl.col("a_dt").dt.truncate("1mo").alias("month"))
        .join(counts, on="month", how="left")
    )
    candidates = pool.select(
        pl.col("month"),
        pl.col("pidx"),
        pl.col("recording_id").alias("candidate_id"),
        pl.col("show_id").alias("cand_show"),
        pl.col("artist_key").alias("cand_artist"),
    )
    frames = []
    for j in range(max(k * 4, k + 2)):
        frame = (
            anchors.with_columns(
                (
                    (pl.col("pair_id").cast(pl.Int64) * 2654435761 + j * 40503)
                    % pl.col("pcount")
                ).alias("pidx")
            )
            .join(candidates, on=["month", "pidx"], how="inner")
            .filter(
                (pl.col("candidate_id") != pl.col("anchor_id"))
                & (pl.col("candidate_id") != pl.col("true_next"))
                & (pl.col("cand_show") != pl.col("show_id"))
                & (pl.col("cand_artist") != pl.col("a_artist_key"))
            )
            .select(
                pl.col("pair_id"),
                pl.col("candidate_id"),
                pl.lit(0, dtype=pl.Int8).alias("label"),
                pl.lit("same_month_other_show", dtype=pl.String).alias("negative_type"),
            )
        )
        frames.append(frame)
    out = pl.concat(frames, how="vertical_relaxed").unique(
        subset=["pair_id", "candidate_id"], keep="first"
    )
    return (
        out.with_columns(
            pl.col("candidate_id").cum_count().over("pair_id").alias("rn")
        )
        .filter(pl.col("rn") <= k)
        .drop("rn")
    )


def build(conn, negatives: int = 4, hard_same_show: bool = False) -> None:
    plays = _load_plays(conn)
    ab = pl.read_parquet(config.AB_DIR / "features.parquet").with_columns(
        pl.col("key_scale").str.to_lowercase()
    )
    plays = plays.join(ab, left_on="recording_id", right_on="mbid", how="inner")
    highs = config.AB_DIR / "highlevel.parquet"
    has_hl = highs.exists()
    if has_hl:
        plays = plays.join(
            pl.read_parquet(highs), left_on="recording_id", right_on="mbid", how="left"
        )
    plays = plays.filter(
        pl.col("bpm").is_not_null()
        & pl.col("key").is_not_null()
        & (pl.col("key") != "")
    )
    print(f"plays in window with features: {plays.height:,} (high-level: {has_hl})")

    # One row per recording for candidate features.
    tracks = plays.sort("airdate_ts").unique(subset=["recording_id"], keep="first")

    # Segment shows on long gaps, then take the next `negatives + 1` rows.
    plays = plays.sort(["show_id", "airdate_ts"]).with_columns(
        pl.col("airdate_ts").shift(1).over("show_id").alias("prev_ts")
    )
    plays = plays.with_columns(
        (
            pl.col("prev_ts").is_null()
            | ((pl.col("airdate_ts") - pl.col("prev_ts")) > config.SEGMENT_GAP_S)
        )
        .cast(pl.Int32)
        .cum_sum()
        .alias("seg")
    )
    lags = [1] + (list(range(2, negatives + 2)) if hard_same_show else [])
    for k in lags:
        plays = plays.with_columns(
            pl.col("recording_id").shift(-k).over("seg").alias(f"cand{k}")
        )

    frames = []
    for k in lags:
        frame = plays.select(_anchor_cols(k, has_hl)).filter(
            pl.col("candidate_id").is_not_null()
        )
        frame = frame.with_columns(
            pl.lit(k, dtype=pl.Int32).alias("lag"),
            pl.lit(1 if k == 1 else 0, dtype=pl.Int8).alias("label"),
            pl.lit("next" if k == 1 else f"same_show_lag{k}", dtype=pl.String).alias(
                "negative_type"
            ),
        )
        frames.append(frame)
    pairs = pl.concat(frames, how="vertical_relaxed")
    pairs = pairs.filter(pl.col("anchor_id") != pl.col("candidate_id"))
    # If a track appears at more than one lag, keep the positive label.
    pairs = pairs.sort("label", descending=True).unique(
        subset=["anchor_id", "candidate_id"], keep="first"
    )
    print(f"positive (+ optional same-show) rows: {pairs.height:,}")

    positives = pairs.filter(pl.col("label") == 1).with_row_index("pair_id")
    month_negatives = _same_month_negatives(positives, plays, negatives)
    print(f"same-month negatives: {month_negatives.height:,}")

    meta = positives.select(
        [
            c
            for c in pairs.columns
            if c not in ("candidate_id", "lag", "label", "negative_type")
        ]
        + [pl.col("pair_id")]
    )
    month_negatives = (
        month_negatives.join(meta, on="pair_id", how="left")
        .with_columns(pl.lit(0, dtype=pl.Int32).alias("lag"))
        .select(pairs.columns)
    )
    pairs = pl.concat([pairs, month_negatives], how="vertical_relaxed")

    # Candidate features.
    candidate_cols = [
        pl.col("recording_id").alias("candidate_id"),
        pl.col("artist").alias("b_artist"),
        pl.col("song").alias("b_title"),
        pl.col("album").alias("b_album"),
        pl.col("year").alias("b_year"),
        pl.col("bpm").alias("b_bpm"),
        pl.col("key").alias("b_key"),
        pl.col("key_scale").alias("b_key_scale"),
        pl.col("danceability").alias("b_danceability"),
        pl.col("onset_rate").alias("b_onset_rate"),
        pl.col("dyn_complexity").alias("b_dyn"),
        pl.col("avg_loudness").alias("b_loudness"),
        pl.col("artist_key").alias("b_artist_key"),
    ]
    if has_hl:
        candidate_cols += [
            pl.col("energy").alias("b_energy"),
            pl.col("mood_aggressive").alias("b_mood_aggressive"),
            pl.col("mood_happy").alias("b_mood_happy"),
            pl.col("mood_sad").alias("b_mood_sad"),
            pl.col("mood_relaxed").alias("b_mood_relaxed"),
            pl.col("mood_party").alias("b_mood_party"),
            pl.col("mood_acoustic").alias("b_mood_acoustic"),
            pl.col("mood_electronic").alias("b_mood_electronic"),
            pl.col("hl_danceability").alias("b_hl_danceability"),
            pl.col("timbre").alias("b_timbre"),
            pl.col("instrumental").alias("b_instrumental"),
        ]
    candidate = tracks.select(candidate_cols)
    pairs = pairs.join(candidate, on="candidate_id", how="inner")

    pairs = pairs.with_columns(
        (pl.col("b_bpm") - pl.col("a_bpm")).alias("bpm_delta"),
        (
            (pl.col("b_bpm") + 1).log() / math.log(2)
            - (pl.col("a_bpm") + 1).log() / math.log(2)
        ).alias("bpm_logratio"),
        (pl.col("b_bpm") - pl.col("a_bpm")).abs().alias("bpm_abs"),
        (pl.col("b_danceability") - pl.col("a_danceability")).alias("dance_delta"),
        (pl.col("b_onset_rate") - pl.col("a_onset_rate")).alias("onset_delta"),
        (pl.col("b_dyn") - pl.col("a_dyn")).alias("dyn_delta"),
        (pl.col("b_loudness") - pl.col("a_loudness")).alias("loudness_delta"),
        (pl.col("a_artist_key") == pl.col("b_artist_key")).cast(pl.Int8).alias("same_artist"),
        (
            pl.col("a_album").is_not_null()
            & (pl.col("a_album") != "")
            & (pl.col("a_album") == pl.col("b_album"))
        )
        .cast(pl.Int8)
        .alias("same_album"),
        (pl.col("b_year") - pl.col("a_year")).alias("year_delta"),
    )
    if has_hl:
        pairs = pairs.with_columns(
            (pl.col("b_energy") - pl.col("a_energy")).alias("energy_delta"),
            (pl.col("b_energy") - pl.col("a_energy")).abs().alias("energy_abs"),
            (pl.col("b_mood_aggressive") - pl.col("a_mood_aggressive")).alias(
                "aggressive_delta"
            ),
            (pl.col("b_mood_happy") - pl.col("a_mood_happy")).alias("happy_delta"),
            (pl.col("b_mood_sad") - pl.col("a_mood_sad")).alias("sad_delta"),
            (pl.col("b_mood_relaxed") - pl.col("a_mood_relaxed")).alias("relaxed_delta"),
            (pl.col("b_mood_party") - pl.col("a_mood_party")).alias("party_delta"),
            (pl.col("b_mood_acoustic") - pl.col("a_mood_acoustic")).alias("acoustic_delta"),
            (pl.col("b_mood_electronic") - pl.col("a_mood_electronic")).alias(
                "electronic_delta"
            ),
            (pl.col("b_hl_danceability") - pl.col("a_hl_danceability")).alias(
                "hl_dance_delta"
            ),
            (pl.col("b_timbre") - pl.col("a_timbre")).alias("timbre_delta"),
            (pl.col("b_instrumental") - pl.col("a_instrumental")).alias(
                "instrumental_delta"
            ),
        )

    camelot = _camelot_table()
    pairs = pairs.join(
        camelot.rename(
            {"key": "a_key", "key_scale": "a_key_scale", "camelot": "a_camelot"}
        ),
        on=["a_key", "a_key_scale"],
        how="left",
    ).join(
        camelot.rename(
            {"key": "b_key", "key_scale": "b_key_scale", "camelot": "b_camelot"}
        ),
        on=["b_key", "b_key_scale"],
        how="left",
    )
    pairs = pairs.with_columns(
        pl.min_horizontal(
            (pl.col("a_camelot") - pl.col("b_camelot")).abs(),
            12 - (pl.col("a_camelot") - pl.col("b_camelot")).abs(),
        ).alias("camelot_dist")
    )

    pairs = pairs.with_columns(
        _text("a").alias("anchor_text"),
        _text("b").alias("candidate_text"),
        pl.when(pl.col("a_dt") < pl.datetime(2022, 1, 1))
        .then(pl.lit("train"))
        .otherwise(pl.lit("test"))
        .alias("split"),
    )

    pairs = pairs.sort(
        ["split", "anchor_id", "candidate_id", "label"],
        descending=[False, False, False, True],
    ).unique(subset=["split", "anchor_id", "candidate_id"], keep="first")

    output = config.DATA / "pairs.parquet"
    pairs.write_parquet(output)
    print(f"wrote {output}: {pairs.height:,} rows")

    summary = pairs.group_by(["split", "label", "negative_type"]).len().sort(
        ["split", "label", "negative_type"]
    )
    print(summary)
    print(
        pairs.group_by("split").agg(
            pl.len().alias("rows"),
            pl.col("label").sum().alias("positives"),
            pl.col("same_artist").mean().round(3).alias("same_artist_rate"),
            pl.col("camelot_dist").is_not_null().mean().round(3).alias("key_coverage"),
        )
    )
