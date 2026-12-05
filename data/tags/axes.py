"""Canonical vibe axes and the per-source mappings onto them.

Every axis is a binary target. The map is an explicit tag -> axis table, not a
word list that gets split: "dark ambient" is one tag, and a whitespace split
would silently map "ambient" into `dark`.

Sources:
  MSD      Last.fm folksonomy, weighted 0-100. Can express all thirteen axes,
           so a missing tag is a negative (weakly supervised).
  Jamendo  three-annotator taxonomy. Only defines some axes, so the rest are
           masked out of the loss for those rows.

Run `python -m data.tags.axes` to print the table.
"""

from __future__ import annotations

AXES: list[str] = [
    "relaxed", "sad", "happy", "aggressive", "party", "danceable",
    "acoustic", "electronic", "instrumental", "energetic", "dark",
    "romantic", "dreamy",
]

# exact Last.fm tags (lowercase) that belong to each axis
MSD_TAGS: dict[str, list[str]] = {
    "relaxed": ["chill", "chillout", "chilled", "mellow", "relaxing", "relaxed",
                "calm", "peaceful", "soothing", "easy listening", "laid back",
                "laidback"],
    "sad": ["sad", "sadness", "melancholy", "melancholic", "melancholia",
            "depressing", "depressive", "tearful", "bittersweet"],
    "happy": ["happy", "upbeat", "cheerful", "joyful", "fun", "feel good",
              "feelgood", "sunny"],
    "aggressive": ["aggressive", "angry", "heavy", "intense", "hard", "rage"],
    "party": ["party", "club", "party music"],
    "danceable": ["dance", "danceable", "dancing", "dance pop"],
    "acoustic": ["acoustic", "unplugged", "acoustic guitar"],
    "electronic": ["electronic", "electronica", "synth", "synthesizer",
                   "electro", "synthpop"],
    "instrumental": ["instrumental", "no vocals", "no vocal", "no voice",
                     "instrumental rock", "instrumental hip hop"],
    "energetic": ["energetic", "driving", "uptempo", "high energy", "fast"],
    "dark": ["dark", "brooding", "sinister", "eerie", "haunting", "bleak",
             "gothic"],
    "romantic": ["romantic", "love", "sexy", "sensual", "tender", "romance"],
    "dreamy": ["dreamy", "ethereal", "atmospheric", "spacey", "trippy",
               "hypnotic"],
}

# Jamendo expert taxonomy -> axis, with the positive class
JAMENDO_TAXONOMY: dict[str, tuple[str, str]] = {
    "mood_relaxed": ("relaxed", "relaxed"),
    "mood_sad": ("sad", "sad"),
    "mood_happy": ("happy", "happy"),
    "mood_aggressive": ("aggressive", "aggressive"),
    "mood_party": ("party", "party"),
    "danceability": ("danceable", "danceable"),
    "mood_acoustic": ("acoustic", "acoustic"),
    "mood_electronic": ("electronic", "electronic"),
    "voice_instrumental": ("instrumental", "instrumental"),
}

MSD_INDEX: dict[str, str] = {t: ax for ax, tags in MSD_TAGS.items() for t in tags}
JAMENDO_AXES = {ax for ax, _ in JAMENDO_TAXONOMY.values()}

# axes a source can speak to; everything else is masked for that row
SOURCE_AXES: dict[str, set[str]] = {
    "msd": set(AXES),
    "jamendo": JAMENDO_AXES,
}


def main() -> None:
    for ax in AXES:
        src = "msd+jamendo" if ax in JAMENDO_AXES else "msd"
        print(f"{ax:13s} {src:11s} {len(MSD_TAGS[ax])} msd tags")
    print(f"\n{len(MSD_INDEX)} last.fm tags -> {len(AXES)} axes")


if __name__ == "__main__":
    main()
