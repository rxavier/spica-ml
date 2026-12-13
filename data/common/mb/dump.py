"""Dump provenance for the MusicBrainz-derived tables.

The extractors used to key their work on existence alone (`if not path.exists()`),
which is wrong across dumps: dropping a new `mbdump.tar.bz2` over the old one left
the previous dump's extracted tables in place and rebuilt the derived parquets
from them, silently. Each derived file now carries a stamp naming the archive it
came from, and is redone when that archive changes.

The stamp is written beside the derived file (`.stamp-<name>`) rather than on the
file's mtime, because `tar -x` restores the archived member timestamps, which say
nothing about which download they came from.
"""

from __future__ import annotations

from pathlib import Path


def archive_stamp(archive: Path) -> str:
    st = archive.stat()
    return f"{archive.name}:{st.st_size}:{int(st.st_mtime)}"


def stamp_path(target: Path) -> Path:
    return target.parent / f".stamp-{target.name}"


def stale(target: Path, archive: Path) -> bool:
    """True when `target` is missing or was produced from a different dump."""
    if not target.exists():
        return True
    marker = stamp_path(target)
    if not marker.exists():
        return True
    return marker.read_text().strip() != archive_stamp(archive)


def mark(target: Path, archive: Path) -> None:
    stamp_path(target).write_text(archive_stamp(archive) + "\n")
