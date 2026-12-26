#!/usr/bin/env python3
"""Count sprites per design in a Solstice training pack and write data/<model>/stats.json for the Model stats tab.

    python stats.py --model d62-1224 --pack /path/to/sprites.jsonl [--older-sources] [--out data/d62-1224/stats.json]

Every row of the pack counts (training and held-out sprites together). A design is the pack's ``design`` key, the
grouping the trainer uses. Sources are grouped as in build.py: Krea 2, azyg0s and, with --older-sources, older sources.
A design whose sprites come from more than one group is counted as mixed.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = {"krea": "Krea 2", "azyg0s": "azyg0s", "other": "Older sources"}
HIST = ["1", "2", "3", "4", "5", "6", "7+"]
TAIL = ["7-8", "9-16", "17-32", "33-64", "65-128", "129+"]
TOP_N = 12


def group(source: str, older_ok: bool) -> str:
    if source.startswith("krea"):
        return "krea"
    if source.startswith("azyg0s"):
        return "azyg0s"
    if older_ok:
        return "other"
    raise ValueError(f"source {source!r} is not Krea or azyg0s; pass --older-sources for a pack that holds them")


def hist_bin(n: int) -> int:
    return min(n, 7) - 1


def tail_bin(n: int) -> int:
    for i, hi in enumerate((8, 16, 32, 64, 128)):
        if n <= hi:
            return i
    return 5


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--older-sources", action="store_true")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or HERE / "data" / args.model / "stats.json"

    opener = gzip.open if args.pack.suffix == ".gz" else open
    designs: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    with opener(args.pack, "rt") as f:
        for line in f:
            d = json.loads(line)
            designs[d.get("design") or d["id"]][group(d["source"], args.older_sources)] += 1

    gids = ["krea", "azyg0s"] + (["other"] if args.older_sources else [])
    # a bar series per group, plus "mixed" for designs that hold sprites from more than one group
    series = gids + ["mixed"]
    hist = {s: [0] * 7 for s in series}
    tail = {s: [0] * 6 for s in series}
    sprites = {g: 0 for g in gids}
    sizes, top = [], []
    for name, c in designs.items():
        n = sum(c.values())
        sizes.append(n)
        for g, k in c.items():
            sprites[g] += k
        s = next(iter(c)) if len(c) == 1 else "mixed"
        hist[s][hist_bin(n)] += 1
        if n >= 7:
            tail[s][tail_bin(n)] += 1
        top.append((n, name))
    top.sort(key=lambda t: (-t[0], t[1]))
    total_s, total_d = sum(sizes), len(sizes)
    tail_d = sum(1 for n in sizes if n >= 7)
    tail_s = sum(n for n in sizes if n >= 7)

    def label(name):  # drop the "<source>:" prefix of the design key; keep only readable names
        base = name.split(":", 1)[1] if ":" in name else name
        return base if base.replace(" ", "").replace("-", "").isalpha() else None

    named = [[label(nm), n] for n, nm in top]
    named = [t for t in named if t[0]][:TOP_N]
    groups = [{"id": s, "name": NAMES.get(s, "Both" if args.model == "d62-1224" else "Mixed")} for s in series
              if s != "mixed" or any(hist["mixed"])]
    for g in groups:
        if g["id"] == "mixed":
            g["name"] = "Both" if len(gids) == 2 else "Mixed"
    series = [g["id"] for g in groups]
    stats = {
        "model": args.model,
        "designs": total_d, "sprites": total_s,
        "median": statistics.median(sizes), "mean": round(total_s / total_d, 1),
        "groups": groups,
        "histLabels": HIST, "hist": {s: hist[s] for s in series},
        "tailLabels": TAIL, "tail": {s: tail[s] for s in series},
        "tailDesigns": tail_d, "tailSprites": tail_s,
        "top": named,
        "spritesBySource": {g: sprites[g] for g in gids},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"{args.model}: {total_d} designs, {total_s} sprites, median {stats['median']}, mean {stats['mean']} -> {out}")


if __name__ == "__main__":
    main()
