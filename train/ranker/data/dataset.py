"""Dataset and catalogue access over the memmapped arrays from ``prepare``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .. import config
from ..config import GENRE_DIM


def load_meta(prep: Path | None = None) -> dict:
    """Prepared metadata, refused if it was built for a different feature schema."""
    path = (prep or config.PREP) / "meta.json"
    meta = json.loads(path.read_text())
    found = meta.get("schema_version")
    if found != config.SCHEMA_VERSION:
        raise SystemExit(
            f"{path} was built for schema {found!r}, this code expects "
            f"{config.SCHEMA_VERSION!r}; rebuild it with train.data.prepare"
        )
    return meta


def unpack_genre(bitmap: np.ndarray) -> np.ndarray:
    """[..., GENRE_STRIDE] uint8 -> [..., N_GENRES + 2] float32."""
    shape = bitmap.shape[:-1]
    bits = np.unpackbits(bitmap[..., : config.GENRE_BYTES], axis=-1, bitorder="little")
    flags = bitmap[..., config.GENRE_FLAG]
    has = (flags & config.GENRE_FLAG_HAS > 0).astype(np.uint8)
    other = (flags & config.GENRE_FLAG_OTHER > 0).astype(np.uint8)
    out = np.concatenate([bits, has[..., None], other[..., None]], axis=-1)
    return out.reshape(shape + (GENRE_DIM,)).astype(np.float32)


def year_features(raw, mean: float, std: float) -> torch.Tensor:
    """[..., 2]: standardised year, and whether the year is known at all.

    0 is the sentinel the pipeline uses for a missing MusicBrainz release year;
    feeding it as a number would put the model at roughly -140 sigma, so the flag
    carries the truth and the value is zeroed instead.
    """
    raw = np.asarray(raw, dtype=np.float32)
    known = raw > 0
    z = np.where(known, (raw - mean) / std, 0.0).astype(np.float32)
    return torch.from_numpy(np.stack([z, known.astype(np.float32)], axis=-1))


class SplitData(Dataset):
    """One row = up to six context tracks and the positive next track."""

    def __init__(self, split: str, prep: Path | None = None, artist_remap: bool = False):
        self.split = split
        self.dir = (prep or config.PREP) / "splits" / split
        self.meta = load_meta(prep)
        self.year_mean = float(self.meta["year_mean"])
        self.year_std = float(self.meta["year_std"])
        self.ctx_ab = np.load(self.dir / "ctx_ab.f32.npy", mmap_mode="r")
        self.ctx_artist = np.load(self.dir / "ctx_artist.i32.npy", mmap_mode="r")
        self.ctx_year = np.load(self.dir / "ctx_year.i16.npy", mmap_mode="r")
        self.ctx_genre = np.load(self.dir / "ctx_genre.u8.npy", mmap_mode="r")
        self.ctx_len = np.load(self.dir / "ctx_len.u8.npy", mmap_mode="r")
        self.ctx_pool = np.load(self.dir / "ctx_pool.i32.npy", mmap_mode="r")
        self.pos_ab = np.load(self.dir / "pos_ab.f32.npy", mmap_mode="r")
        self.pos_artist = np.load(self.dir / "pos_artist.i32.npy", mmap_mode="r")
        self.pos_year = np.load(self.dir / "pos_year.i16.npy", mmap_mode="r")
        self.pos_genre = np.load(self.dir / "pos_genre.u8.npy", mmap_mode="r")
        self.pos_pool = np.load(self.dir / "pos_pool.i32.npy", mmap_mode="r")
        self.source = np.load(self.dir / "source.u8.npy", mmap_mode="r")
        ll_path = (prep or config.PREP) / "pool" / "lowlevel.f32.npy"
        if not ll_path.exists():
            raise FileNotFoundError(
                f"{ll_path} missing: rebuild with train.data.prepare (the catalogue carries ll_* inline)"
            )
        self.lowlevel = np.load(ll_path, mmap_mode="r")
        self.ll_mean = np.asarray(self.meta["lowlevel_mean"], dtype=np.float32)
        self.ll_std = np.asarray(self.meta["lowlevel_std"], dtype=np.float32)
        # Optional AB vector block (THPCP/HPCP), written by prepare when the
        # vectors source is available. Absent means the model runs without it.
        vec_ctx = self.dir / "ctx_vectors.f32.npy"
        vec_pos = self.dir / "pos_vectors.f32.npy"
        self.ctx_vectors = np.load(vec_ctx, mmap_mode="r") if vec_ctx.exists() else None
        self.pos_vectors = np.load(vec_pos, mmap_mode="r") if vec_pos.exists() else None
        # Cold-start runs map held-out artists to OOV in training as well.
        self.artist_remap = None
        if artist_remap:
            path = (prep or config.PREP) / "artist_remap.i32.npy"
            if not path.exists():
                raise FileNotFoundError(f"{path} missing; run train.data.splits first")
            self.artist_remap = np.load(path)

    def __len__(self) -> int:
        return len(self.ctx_len)

    def lowlevel_of(self, ids: np.ndarray) -> torch.Tensor:
        raw = np.asarray(self.lowlevel[np.maximum(ids, 0)], dtype=np.float32)
        return torch.from_numpy(np.clip((raw - self.ll_mean) / self.ll_std, -10.0, 10.0))

    def __getitem__(self, i: int) -> dict:
        ctx_artist = np.array(self.ctx_artist[i], dtype=np.int64)
        pos_artist = int(self.pos_artist[i])
        if self.artist_remap is not None:
            ctx_artist = self.artist_remap[ctx_artist]
            pos_artist = int(self.artist_remap[pos_artist])
        n = int(self.ctx_len[i])
        return {
            "ctx_ab": torch.from_numpy(np.array(self.ctx_ab[i])),
            "ctx_artist": torch.from_numpy(ctx_artist),
            "ctx_year": year_features(self.ctx_year[i], self.year_mean, self.year_std),
            "ctx_genre": torch.from_numpy(unpack_genre(np.array(self.ctx_genre[i]))),
            "ctx_lowlevel": self.lowlevel_of(np.asarray(self.ctx_pool[i])),
            "ctx_pool": torch.from_numpy(np.array(self.ctx_pool[i], dtype=np.int64)),
            "ctx_len": torch.tensor(n, dtype=torch.long),
            "pos_ab": torch.from_numpy(np.array(self.pos_ab[i])),
            "pos_artist": torch.tensor(pos_artist, dtype=torch.long),
            "pos_year": year_features(np.array([self.pos_year[i]]),
                                      self.year_mean, self.year_std)[0],
            "pos_genre": torch.from_numpy(unpack_genre(np.array(self.pos_genre[i]))),
            "pos_lowlevel": self.lowlevel_of(np.array([self.pos_pool[i]]))[0],
            "pos_pool": torch.tensor(int(self.pos_pool[i]), dtype=torch.long),
            "anchor": torch.tensor(int(self.ctx_pool[i, max(n - 1, 0)]), dtype=torch.long),
            "source": torch.tensor(int(self.source[i]), dtype=torch.long),
            **({"ctx_vectors": torch.from_numpy(np.array(self.ctx_vectors[i])),
                "pos_vectors": torch.from_numpy(np.array([self.pos_vectors[i]]))[0]}
               if self.ctx_vectors is not None else {}),
        }


class PoolData:
    """The catalogue, used to draw pooled candidates for evaluation."""

    def __init__(self, prep: Path | None = None):
        path = (prep or config.PREP) / "pool"
        self.ab = np.load(path / "ab.f32.npy", mmap_mode="r")
        self.artist = np.load(path / "artist.i32.npy", mmap_mode="r")
        self.year = np.load(path / "year.i16.npy", mmap_mode="r")
        self.genre = np.load(path / "genre.u8.npy", mmap_mode="r")
        self.meta = load_meta(prep)
        self.year_mean = float(self.meta["year_mean"])
        self.year_std = float(self.meta["year_std"])
        ll_path = (prep or config.PREP) / "pool" / "lowlevel.f32.npy"
        self.lowlevel = np.load(ll_path, mmap_mode="r") if ll_path.exists() else None
        vec_path = (prep or config.PREP) / "pool" / "vectors.f32.npy"
        self.vectors = np.load(vec_path, mmap_mode="r") if vec_path.exists() else None
        self.ll_mean = np.asarray(self.meta["lowlevel_mean"], dtype=np.float32)
        self.ll_std = np.asarray(self.meta["lowlevel_std"], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.artist)

    def batch(self, idx: np.ndarray) -> dict:
        year = year_features(self.year[idx], self.year_mean, self.year_std).numpy()
        out = {
            "ab": torch.from_numpy(np.array(self.ab[idx])),
            "artist": torch.from_numpy(np.array(self.artist[idx], dtype=np.int64)),
            "year": torch.from_numpy(year),
            "genre": torch.from_numpy(unpack_genre(np.array(self.genre[idx]))),
            "lowlevel": torch.from_numpy(np.clip(
                (np.asarray(self.lowlevel[np.maximum(idx, 0)], dtype=np.float32)
                 - self.ll_mean) / self.ll_std, -10.0, 10.0
            )),
        }
        if self.vectors is not None:
            out["vectors"] = torch.from_numpy(
                np.asarray(self.vectors[np.maximum(idx, 0)], dtype=np.float32))
        return out
