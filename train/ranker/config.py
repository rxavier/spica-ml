"""Paths and shared constants for the transition ranker.

No path is hard-coded. All four are environment variables, and the three derived
ones fall back to subdirectories of ``SPICA_WORK``::

    SPICA_WORK   scratch root for data, prepared arrays and runs (default ./work)
    SPICA_RAW    the published parquet        (default $SPICA_WORK/data)
    SPICA_PREP   the prepared arrays          (default $SPICA_WORK/prep)
    SPICA_RUNS   checkpoints and results      (default $SPICA_WORK/runs)

Point ``SPICA_WORK`` somewhere with room for a few GB; ``work/`` is git-ignored.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

WORK = Path(os.environ.get("SPICA_WORK", Path.cwd() / "work")).expanduser()
RAW = Path(os.environ.get("SPICA_RAW", WORK / "data")).expanduser()
PREP = Path(os.environ.get("SPICA_PREP", WORK / "prep")).expanduser()
RUNS = Path(os.environ.get("SPICA_RUNS", WORK / "runs")).expanduser()

SPLITS = ("train", "val", "test")

# Row layout: up to 6 context tracks and one positive. Negatives are sampled at
# training time, never stored.
N_CTX = 6

# Genre encoding: a fixed-size set of genres per track, stored as a bitmap.
#
# A dense float32 multi-hot of [tracks, 512] would be 2 KB per track and per batch
# item; the bitmap is 64 bytes, and the data loader expands it on the fly.
#
#   bytes 0..63   one bit per genre (512 bits), bit i = genre i is present
#   byte  64      flags: bit 0 = the track has any genre at all,
#                        bit 1 = it had genres that fell outside the vocabulary
#
# The flags byte is what lets the model tell "no genre data" from "genres we do
# not encode"; without it those two cases look identical.
N_GENRES = 512
GENRE_BYTES = N_GENRES // 8
GENRE_FLAG = GENRE_BYTES  # index of the flags byte inside the per-track record
GENRE_STRIDE = GENRE_BYTES + 1
GENRE_FLAG_HAS = 1
GENRE_FLAG_OTHER = 2

# AcousticBrainz high-level vector: 18 classifiers, 71 probabilities.
AB_DIM = 71

# What the model actually consumes per track: the genre bitmap plus the two flags.
GENRE_DIM = N_GENRES + 2

# AcousticBrainz lowlevel: the numeric scalar columns the extractor emits. These
# plus the year are the whole model input: dropping the 71 high-level classifiers
# changes validation R@1 by nothing on identical rows (see RESULTS.md), so the
# Gaia/SVM path is not part of the release.
#
# The catalogue ships all 527, but 85 of them are undefined on >=99% of tracks
# (the key, hpcp-crest and silence-rate families), so they are constant once
# filled and carry no signal. prepare drops any column that is undefined on more
# than 1 - LOWLEVEL_MIN_FINITE of the catalogue; the width the model sees is
# len(meta["lowlevel"]["columns"]), not this constant.
LOWLEVEL_DIM = 527
LOWLEVEL_MIN_FINITE = 0.01

# Columns describing the encoded file rather than the music. AcousticBrainz
# features come from crowd submissions in arbitrary formats, so these encode the
# submitter's rip and shift against our own audio; they are dropped from the model
# input (measured: zeroing them leaves validation R@1 unchanged).
# Columns whose standard deviation is below float32 resolution: standardising them
# amplifies rounding noise rather than signal.
LOWLEVEL_MIN_STD = 1e-6

LOWLEVEL_PROVENANCE = (
    "ll_metadata_audio_properties_bit_rate",
    "ll_metadata_audio_properties_sample_rate",
    "ll_metadata_audio_properties_replay_gain",
)

# Bumped when the meaning of the 71 dims or the genre layout changes, so a model
# artifact can refuse inputs it was not trained on.
SCHEMA_VERSION = "ab71-v2"


@dataclass(frozen=True)
class ModelConfig:
    """Architecture hyperparameters. One definition, overridden by CLI flags.

    Data-format constants (above) are not here: they are properties of the
    prepared arrays and cannot be changed without rebuilding them.
    """

    d_model: int = 128
    hidden: int = 256
    artist_dim: int = 64
    year_dim: int = 16
    dropout: float = 0.1
    use_transformer: bool = False  # context transformer + candidate cross-attention
    layers: int = 2
    nhead: int = 4
    ff: int = 256
    use_artist: bool = True
    use_year: bool = True
    use_genre: bool = True
    use_lowlevel: bool = True
    lowlevel_dim: int = LOWLEVEL_DIM  # overwritten from the prepared data
    # AB vector groups (THPCP/HPCP) as their own input block, separate from the
    # 377 lowlevel scalars: the harmonic profile reproduces locally where the
    # key string does not (see prepare.write_vectors).
    use_vectors: bool = False
    vector_dim: int = 0  # overwritten from the prepared data
    use_context: bool = True  # False zeroes the summary: the null test
    # Feed the candidate-minus-anchor delta of the raw features (AB + lowlevel) to
    # the head. The encoder stays context-free so the catalogue can be precomputed;
    # the delta is per (anchor, candidate) and costs a subtraction plus one small
    # linear at scoring time.
    use_delta: bool = False
    delta_dim: int = LOWLEVEL_DIM  # overwritten from the prepared data


def run_dir(name: str) -> Path:
    """Directory for one training run, created on demand."""
    p = RUNS / name
    p.mkdir(parents=True, exist_ok=True)
    return p
