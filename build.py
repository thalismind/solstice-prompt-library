#!/usr/bin/env python3
"""Build the data files for the Solstice Prompt Library.

Reads the Solstice training captions (the full caption of every row in the training pack), extracts words and
multi-word concepts, counts them, files each one in the category tree from ``lexicon.py`` / ``data/categories.tsv``, adds
how each entry tokenizes with the T5Gemma tokenizer (and which pieces the Prism 60M encoder does not keep), and writes the
site's JSON files into ``data/``. Run it from the Solstice training repo's venv (needs numpy, scipy, tokenizers, Pillow).

    python build.py --pack /path/to/sprites.jsonl --filters /path/to/site_filters.json \
        --tokenizer /path/to/tokenizer.json --prism /path/to/model.safetensors \
        [--sprites sprites.npz] [--out .]

``--filters`` is a JSON file of content filters kept with the training data (not part of this repo). ``--sprites`` is an
npz of 32 px palette sprites (``ids``, ``index``, ``palette``) for the thumbnails; ``python build.py pick-sprites`` writes
the id list to cut it from the training pack.

Thumbnails come ONLY from the safe-tier image allow-list (sprite ids rated G or PG, written by the training repo's
``scripts/release/safe_image_ids.py``). It is read by default from ``safe_image_ids.txt`` next to this file (gitignored)
or from ``$SOLSTICE_SAFE_IDS``; ``--safe-ids`` overrides. With no allow-list the thumbnail steps stop with an error: no
sprite image is ever picked by caption words alone. Words, entries and example captions are not filtered by it.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lexicon  # noqa: E402
import os  # noqa: E402

WORD_RE = re.compile(r"[a-z0-9]+(?:['’-][a-z0-9]+)*")
QUOTE_RE = re.compile(r"\"[^\"]*\"|“[^”]*”")
SEG_RE = re.compile(r"[,;:()\[\]]|\.(?:\s|$)")
PREFIX = "pixel art, 32px, "
MAX_TOKENS = 64

KREA_SOURCES = ("krea",)        # source names starting with these
AZYG_SOURCES = ("azyg0s",)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


GROUP_LABELS = {"krea": "Krea", "azyg0s": "azyg0s", "other": "older sources"}


def src_group(source: str, older_ok: bool = False) -> str:
    if source.startswith(KREA_SOURCES):
        return "krea"
    if source.startswith(AZYG_SOURCES):
        return "azyg0s"
    if older_ok:
        return "other"
    raise ValueError(f"source {source!r} is not Krea or azyg0s; pass --older-sources for a pack that holds them")


def open_text(p: Path):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)


# ------------------------------------------------------------------------------------------------------------------------
# loading and filtering
# ------------------------------------------------------------------------------------------------------------------------
class Filters:
    def __init__(self, path: Path | None):
        d = json.loads(path.read_text()) if path else {}
        self.id_pats = d.get("drop_id_patterns", [])
        self.sources = set(d.get("drop_sources", []))
        self.drop_words = set(d.get("drop_caption_words", []))
        self.drop_phrases = [p for p in d.get("drop_caption_phrases", [])]
        self.skip_words = set(d.get("example_skip_words", []))
        self.people = set(d.get("people_words", []))
        self.ethnic = set(d.get("people_ethnicity_words", []))
        allow = set(d.get("name_allow", []))
        names = [n for n in d.get("name_blocklist", []) if n not in allow]
        self.name_words = {n for n in names if " " not in n}
        self.name_phrases = [n for n in names if " " in n]
        self.entry_block = set(d.get("entry_blocklist", []))
        self.counts = collections.Counter()

    def drop_record(self, rid: str, source: str, exposed: bool) -> str | None:
        if source in self.sources:
            return "labelled set"
        if any(p in rid for p in self.id_pats):
            return "labelled set"
        return None

    def drop_text(self, words: list[str], text: str) -> str | None:
        if any(w in self.drop_words for w in words):
            return "caption words"
        if any(p in text for p in self.drop_phrases):
            return "caption words"
        if any(w in self.name_words for w in words) or any(p in text for p in self.name_phrases):
            return "names"
        return None

    def example_ok(self, words: list[str]) -> bool:
        return not any(w in self.skip_words for w in words)


def caption_words(text: str) -> tuple[str, list[list[str]]]:
    """Lower-case, drop quoted text, split into comma segments of word tokens."""
    t = QUOTE_RE.sub(" ", text.lower()).replace("’", "'")
    segs = []
    for s in SEG_RE.split(t):
        ws = [w[:-2] if w.endswith("'s") else w for w in WORD_RE.findall(s)]
        ws = [w for w in ws if w]
        if ws:
            segs.append(ws)
    return t, segs


def full_caption(row, cell) -> str:
    """The full caption of a sprite as the trainer builds it: the design row, then the sprite's own line if it adds
    words (the row is left off when the line already contains it). A pack line without a row keeps its cell."""
    row, cell = (row or "").strip(), (cell or "").strip()
    if not cell or cell == row:
        return row
    if not row or row in cell:
        return cell
    return f"{row}, {cell}"


def default_safe_ids() -> Path | None:
    env = os.environ.get("SOLSTICE_SAFE_IDS")
    if env:
        return Path(env)
    p = HERE / "safe_image_ids.txt"
    return p if p.exists() else None


def read_safe_ids(path: Path | None) -> set[str]:
    """The safe-tier image allow-list: one sprite id per line ('#' comments). Missing -> error (fail closed)."""
    if path is None or not path.exists():
        sys.exit("thumbnails need the safe-tier image allow-list (safe_image_ids.txt here, $SOLSTICE_SAFE_IDS or "
                 "--safe-ids; made by scripts/release/safe_image_ids.py in the training repo). GitHub gets no nude sprites.")
    ids = {l.split()[0] for l in open(path) if l.strip() and not l.startswith("#")}
    if not ids:
        sys.exit(f"{path}: empty safe-tier allow-list")
    log(f"safe-tier image allow-list: {len(ids)} ids from {path}")
    return ids


def load_records(args, flt: Filters, safe_ids: set[str] | None = None):
    """Yield dicts: text, segs, design, group, sid (sprite id), ok_example. Only the training pack's captions."""
    recs = []
    if args.pack:
        log("reading", args.pack)
        with open_text(args.pack) as f:
            for i, line in enumerate(f):
                d = json.loads(line)
                rid, source = d["id"], d["source"]
                why = flt.drop_record(rid, source, bool(d.get("exposed")))
                text = full_caption(d.get("row"), d.get("cell"))
                low, segs = caption_words(text)
                words = [w for s in segs for w in s]
                why = why or flt.drop_text(words, low)
                if why:
                    flt.counts["pack: " + why] += 1
                    continue
                flt.counts["pack: kept"] += 1
                recs.append({"text": text, "segs": segs, "design": d.get("design") or rid, "group": src_group(source, args.older_sources),
                             "sid": int(d.get("i", i)), "ex": flt.example_ok(words),
                             "safe": safe_ids is not None and rid in safe_ids,   # image allow-list (thumbnails only)
                             "people": _has_people(words, flt)})
    return recs


def _has_people(words, flt):
    return any(w in flt.people or w.rstrip("s") in flt.people for w in words)


# ------------------------------------------------------------------------------------------------------------------------
# normalisation (case, plurals)
# ------------------------------------------------------------------------------------------------------------------------
def singular_candidates(w: str) -> list[str]:
    out = []
    if w in lexicon.IRREGULAR_PLURALS:
        return [lexicon.IRREGULAR_PLURALS[w]]
    if len(w) < 4 or not w.endswith("s") or w.endswith(("ss", "us", "is", "'s")):
        return out
    if w.endswith("ies") and len(w) > 4:
        out.append(w[:-3] + "y")
    if w.endswith("ves"):
        out += [w[:-3] + "f", w[:-3] + "fe"]
    if w.endswith(("ches", "shes", "xes", "zes", "sses", "oes")):
        out.append(w[:-2])
    out.append(w[:-1])
    return out


def build_lemmas(df: collections.Counter) -> dict[str, str]:
    """Map plural surface forms onto a singular form that also occurs in the captions."""
    lem = {}
    for w in df:
        if w in lexicon.KEEP_PLURAL:
            continue
        if "-" in w:   # hyphenated: singularise the last part
            head, _, last = w.rpartition("-")
            for c in singular_candidates(last):
                if f"{head}-{c}" in df or (c in df and df[c] >= 3):
                    if f"{head}-{c}" in df:
                        lem[w] = f"{head}-{c}"
                    break
            continue
        for c in singular_candidates(w):
            if c in df and c not in lexicon.NOT_SINGULAR:
                lem[w] = c
                break
    return lem


# ------------------------------------------------------------------------------------------------------------------------
# counting
# ------------------------------------------------------------------------------------------------------------------------
def count_all(recs, flt: Filters):
    log("counting surface words")
    df = collections.Counter()
    for r in recs:
        df.update({w for s in r["segs"] for w in s})
    lem = build_lemmas(df)
    for r in recs:
        r["segs"] = [[lem.get(w, w) for w in s] for s in r["segs"]]
    forms = collections.defaultdict(collections.Counter)
    for w, c in df.items():
        forms[lem.get(w, w)][w] += c
    return lem, forms


def ngram_candidates(recs, stop: set, min_caps: int, min_designs: int):
    """Count 2..4-word n-grams inside comma segments (training captions only) and keep collocations."""
    log("counting n-grams")
    uni = collections.Counter()
    ng = collections.Counter()
    ngd = collections.defaultdict(set)
    n_caps = 0
    for r in recs:
        n_caps += 1
        seen = set()
        for s in r["segs"]:
            uni.update(set(s))
            L = len(s)
            for n in (2, 3, 4):
                for i in range(L - n + 1):
                    g = tuple(s[i:i + n])
                    if g[0] in stop or g[-1] in stop or g in seen:
                        continue
                    if n == 2 and any(w in stop for w in g):
                        continue
                    if any(w.isdigit() for w in g):
                        continue
                    seen.add(g)
        for g in seen:
            ng[g] += 1
            if len(ngd[g]) < min_designs:
                ngd[g].add(r["design"])
    keep = {}
    N = max(1, n_caps)
    for g, c in ng.items():
        if c < min_caps or len(ngd[g]) < min_designs:
            continue
        # normalised PMI of the first word vs the rest (a phrase that is more than the sum of its words)
        a, b = uni[g[0]], uni[g[-1]]
        pmi = math.log(c * N / (a * b)) if len(g) == 2 else math.log(c * N / (a * b)) / 1.5
        npmi = pmi / -math.log(c / N)
        keep[g] = (c, npmi)
    return keep, uni


def select_phrases(cands: dict, uni: collections.Counter, stop: set, lexphr: set):
    """Pick the phrases shown as entries: curated phrases always, else collocations scored by NPMI."""
    chosen = {}
    for g, (c, npmi) in cands.items():
        name = " ".join(g)
        if name in lexphr:
            chosen[g] = (c, npmi, "lexicon")
            continue
        content = [w for w in g if w not in stop]
        if len(g) >= 3 and len(content) < 2:
            continue
        thr = lexicon.PHRASE_NPMI.get(len(g), 0.3)
        if npmi >= thr:
            chosen[g] = (c, npmi, "collocation")
    # drop an n-gram that is almost always inside a longer chosen one, and a longer one that adds nothing
    names = sorted(chosen, key=len)
    for g in names:
        if g not in chosen:
            continue
        for h in list(chosen):
            if len(h) <= len(g) or h not in chosen:
                continue
            if _contains(h, g) and chosen[h][0] >= 0.9 * chosen[g][0] and chosen[g][2] != "lexicon":
                chosen.pop(g, None)
                break
    return chosen


def _contains(h, g):
    n = len(g)
    return any(h[i:i + n] == g for i in range(len(h) - n + 1))


def lexicon_phrases(lem: dict) -> dict[tuple, list[str]]:
    """Hand-listed phrases (lemmatised like the captions) plus colour-shade patterns."""
    out = {}
    for term, cats in lexicon.lexicon_map().items():
        if " " in term:
            out[tuple(lem.get(w, w) for w in term.split())] = cats
    colours = lexicon._COLOURS_BASIC.split() + lexicon._COLOUR_SHADES
    for m in lexicon._COLOUR_MODS.split():
        for c in colours:
            out.setdefault((m, c), ["Colour/Shades & tones"])
    basic = lexicon._COLOURS_BASIC.split()
    for a in basic:
        for b in basic:
            if a != b:
                out.setdefault((a, "and", b), ["Colour/Colour compounds"])
    return out


def count_phrases(recs, phrases: set[tuple]) -> collections.Counter:
    by_first = collections.defaultdict(list)
    for p in phrases:
        by_first[p[0]].append(p)
    c = collections.Counter()
    for r in recs:
        seen = set()
        for s in r["segs"]:
            for i, w in enumerate(s):
                for p in by_first.get(w, ()):
                    if tuple(s[i:i + len(p)]) == p:
                        seen.add(p)
        c.update(seen)
    return c


def read_categories(path: Path) -> dict[str, tuple[list[str], str]]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                out[parts[0]] = ([c for c in parts[1].split("|") if c], parts[2])
    return out


NOUNISH_TOPS = {"People", "Animals", "Creatures", "Plants", "Food & drink", "Objects", "Clothing", "Vehicles", "Places",
                "Nature & sky", "Symbols & UI", "Parts & details"}
NOUNISH_LEAVES = {"Look/Material", "Look/Pattern & texture", "Colour/Basic colours", "Colour/Shades & tones"}


def phrase_ok(g: tuple, cat_of) -> bool:
    """Heuristic for collocations that no categorisation pass has seen yet: must end in a noun-like word."""
    last = cat_of(g[-1])
    first = cat_of(g[0])
    if first and first[0] in ("Composition/Count & quantity", "Grammar/Function words"):
        return False
    return bool(last) and (last[0].split("/")[0] in NOUNISH_TOPS or last[0] in NOUNISH_LEAVES)


# ------------------------------------------------------------------------------------------------------------------------
# entries and statistics
# ------------------------------------------------------------------------------------------------------------------------
def make_entries(recs, lem, forms, cats_tsv, flt: Filters, min_caps: int, min_designs: int):
    lexmap = lexicon.lexicon_map()
    lexmap_lem = {}
    for t, c in lexmap.items():
        lexmap_lem[" ".join(lem.get(w, w) for w in t.split())] = c

    def cat_of(term):
        if term in lexmap_lem:
            return lexmap_lem[term]
        c = cats_tsv.get(term)
        if c and c[1] != "drop" and c[0]:
            return c[0]
        return None

    cands, uni = ngram_candidates(recs, lexicon.STOPWORDS, min_caps, min_designs)
    chosen = select_phrases(cands, uni, lexicon.STOPWORDS, set())
    lp = lexicon_phrases(lem)
    pcount = count_phrases(recs, set(lp))
    phrases = {}
    for g, c in pcount.items():
        info = cats_tsv.get(" ".join(g))
        if info and info[1] == "drop":          # a reviewed drop also removes a hand-listed phrase
            flt.counts["phrase dropped (categorisation)"] += 1
            continue
        if c >= 5:
            phrases[g] = "lexicon"
    for g, (c, npmi, how) in chosen.items():
        name = " ".join(g)
        if g in phrases:
            continue
        info = cats_tsv.get(name)
        if info:
            if info[1] == "drop":
                flt.counts["phrase dropped (categorisation)"] += 1
                continue
            phrases[g] = "collocation"
        elif phrase_ok(g, cat_of):
            phrases[g] = "collocation"
        else:
            flt.counts["phrase dropped (heuristic)"] += 1
    log(f"{len(phrases)} phrases")
    return phrases, cat_of


def assign(term: str, cat_of, cats_tsv, lexmap_terms: set, head_cat):
    """-> (categories, method)"""
    if term in lexmap_terms:
        return cat_of(term), "lexicon"
    c = cats_tsv.get(term)
    if c and c[0] and c[1] != "drop":
        return c[0], {"llm": "llm-assisted", "wordnet": "wordnet", "rule": "rule", "manual": "manual"}.get(c[1], c[1])
    if " " in term:
        h = head_cat(term)
        if h:
            return h, "head word"
    return ["Other/Uncategorised"], "none"


def build_matrix(recs, terms: dict[str, int], phrases: dict[tuple, str]):
    """Sparse caption x entry matrix (1 if the caption contains the entry)."""
    from scipy import sparse
    by_first = collections.defaultdict(list)
    for g in phrases:
        by_first[g[0]].append(g)
    rows, cols = [], []
    for i, r in enumerate(recs):
        found = set()
        for s in r["segs"]:
            for k, w in enumerate(s):
                j = terms.get(w)
                if j is not None:
                    found.add(j)
                for g in by_first.get(w, ()):
                    if tuple(s[k:k + len(g)]) == g:
                        found.add(terms[" ".join(g)])
        rows += [i] * len(found)
        cols += found
    X = sparse.csr_matrix((np.ones(len(rows), np.float32), (np.array(rows), np.array(cols))), shape=(len(recs), len(terms)))
    return X


def bigram_combos(recs, stop: set, keep_terms: set):
    """Adjacent word pairs inside segments (training captions): -> {word: Counter(prev)}, {word: Counter(next)}."""
    before = collections.defaultdict(collections.Counter)
    after = collections.defaultdict(collections.Counter)
    for r in recs:
        seen = set()
        for s in r["segs"]:
            for a, b in zip(s, s[1:]):
                if a in stop or b in stop or (a, b) in seen:
                    continue
                seen.add((a, b))
                if b in keep_terms:
                    before[b][a] += 1
                if a in keep_terms:
                    after[a][b] += 1
    return before, after


def stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def pick_examples(term: str, rows: np.ndarray, recs, flt: Filters, n=3):
    """Up to n short, safe example captions, preferring Krea / azyg0s and distinct designs."""
    if len(rows) > 600:
        rows = sorted(rows, key=lambda i: stable_hash(f"{term}:{i}"))[:600]
    else:
        rows = sorted(rows, key=lambda i: stable_hash(f"{term}:{i}"))
    pref = {"krea": 0, "azyg0s": 0, "other": 1}
    cand = []
    for i in rows:
        r = recs[i]
        if not r["ex"] or not ok_people(r, flt):
            continue
        L = len(r["text"])
        if L > 150:
            continue
        if any(w in flt.entry_block for s in r["segs"] for w in s):
            continue
        cand.append((pref[r["group"]], 0 if 25 <= L <= 110 else 1, i))
    cand.sort()
    out, designs, texts = [], set(), set()
    for _, _, i in cand:
        r = recs[i]
        key = r["text"].lower()
        if r["design"] in designs or key in texts:
            continue
        designs.add(r["design"])
        texts.add(key)
        out.append(i)
        if len(out) >= n:
            break
    return out


def ok_people(r, flt: Filters) -> bool:
    """Examples never describe people by ethnicity."""
    if not r["people"]:
        return True
    return not any(w in flt.ethnic for s in r["segs"] for w in s)


# ------------------------------------------------------------------------------------------------------------------------
# tokenizer
# ------------------------------------------------------------------------------------------------------------------------
def load_tokenizer(path: Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def load_remap(path: Path) -> np.ndarray:
    """Prism's `remap` buffer (Gemma id -> row of its pruned embedding table) read straight from the safetensors file."""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        info = header["remap"]
        assert info["dtype"] == "I64"
        a, b = info["data_offsets"]
        f.seek(8 + n + a)
        return np.frombuffer(f.read(b - a), dtype="<i8").copy()


def write_prism_keep(remap, unk_id, path: Path) -> int:
    """The prompt checker's copy of the vocabulary map: one bit per Gemma id (LSB first), set when the id has its own row
    of Prism's table, clear when it maps to the <unk> row. Returns the table's row count (set bits + the <unk> row)."""
    bits = np.asarray(remap) != remap[unk_id]
    path.write_bytes(np.packbits(bits, bitorder="little").tobytes())
    return int(bits.sum()) + 1


def prism_unknown(ids, remap, unk_id) -> list[int]:
    if remap is None:
        return []
    unk_row = int(remap[unk_id])
    return [i for i in ids if i != unk_id and int(remap[i]) == unk_row]


# ------------------------------------------------------------------------------------------------------------------------
# thumbnails
# ------------------------------------------------------------------------------------------------------------------------
THUMB_COLS, THUMB_ROWS, THUMB_PER = 16, 8, 4          # 128 sprites per sheet = 32 entries x 4


def pick_thumbs(order, X_csc, recs, flt, min_designs: int, max_entries: int, names=None):
    """Entry index -> list of record indices (Krea / azyg0s training sprites on the safe-tier image allow-list, distinct
    designs). The allow-list decides; the caption checks stay as a second layer."""
    picks = {}
    for j in order:
        if len(picks) >= max_entries:
            break
        rows = X_csc.indices[X_csc.indptr[j]:X_csc.indptr[j + 1]]
        good = [i for i in rows if recs[i]["safe"] and recs[i]["group"] in ("krea", "azyg0s") and recs[i]["ex"] and ok_people(recs[i], flt)]   # people allowed (user 12-17: SFW thumbnails for swimsuit etc.)
        if len({recs[i]["design"] for i in good}) < min_designs:
            continue
        good.sort(key=lambda i: stable_hash(f"th:{names[j] if names else j}:{i}"))   # stable across rebuilds
        out, designs = [], set()
        for i in good:
            if recs[i]["design"] in designs:
                continue
            designs.add(recs[i]["design"])
            out.append(i)
            if len(out) == THUMB_PER:
                break
        if len(out) == THUMB_PER:
            picks[j] = out
    return picks


def render_sheets(picks: dict, recs, sprites_npz: Path, out_dir: Path, entry_rank: dict):
    """Pack the picked sprites into PNG sheets (one entry's sprites side by side). -> entry -> [sheet, slot]."""
    from PIL import Image
    z = np.load(sprites_npz)
    pos = {int(s): k for k, s in enumerate(z["ids"])}
    index, palette = z["index"], z["palette"]
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.glob("s*.png")) + list(out_dir.glob("s*.webp")):
        old.unlink()
    unsafe = [recs[i]["sid"] for v in picks.values() for i in v if not recs[i]["safe"]]
    if unsafe:
        sys.exit(f"{len(unsafe)} picked sprites are not on the safe-tier image allow-list; refusing to render")
    per_sheet = THUMB_COLS * THUMB_ROWS // THUMB_PER
    ents = sorted(picks, key=lambda j: entry_rank[j])
    where, missing = {}, 0
    for sheet in range(0, (len(ents) + per_sheet - 1) // per_sheet):
        img = np.zeros((THUMB_ROWS * 32, THUMB_COLS * 32, 4), np.uint8)
        for slot, j in enumerate(ents[sheet * per_sheet:(sheet + 1) * per_sheet]):
            for k, i in enumerate(picks[j]):
                p = pos.get(recs[i]["sid"])
                if p is None:
                    missing += 1
                    continue
                idx = index[p].astype(np.int64)
                rgb = palette[p][np.clip(idx - 1, 0, None)]
                a = (idx > 0).astype(np.uint8) * 255
                cell = slot * THUMB_PER + k
                y, x = divmod(cell, THUMB_COLS)
                img[y * 32:(y + 1) * 32, x * 32:(x + 1) * 32, :3] = rgb
                img[y * 32:(y + 1) * 32, x * 32:(x + 1) * 32, 3] = a
            where[j] = [sheet, slot]
        # lossless WebP: about half the size of an optimised PNG for these sheets
        Image.fromarray(img, "RGBA").save(out_dir / f"s{sheet}.webp", lossless=True, method=6)
    if missing:
        log(f"warning: {missing} picked sprites are not in {sprites_npz}; rerun pick-sprites and recut the npz")
    return where


# ------------------------------------------------------------------------------------------------------------------------
# main
# ------------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", default="build", choices=["build", "pick-sprites", "terms"])
    ap.add_argument("--pack", type=Path, help="training captions (sprites.jsonl, optionally .gz)")
    ap.add_argument("--model", default="", help="model release this pack trained (e.g. d62-1224); shown on the page")
    ap.add_argument("--older-sources", action="store_true",
                    help="the pack also holds sprites from older sources (not Krea / azyg0s); count them as a third group")
    ap.add_argument("--filters", type=Path, help="content filter lists (JSON, kept with the training data)")
    ap.add_argument("--tokenizer", type=Path, help="T5Gemma tokenizer.json")
    ap.add_argument("--prism", type=Path, help="safetensors file holding the Prism model's remap buffer")
    ap.add_argument("--sprites", type=Path, help="npz of 32 px sprites (ids, index, palette) for thumbnails")
    ap.add_argument("--safe-ids", type=Path, default=None,
                    help="safe-tier image allow-list (default: safe_image_ids.txt here or $SOLSTICE_SAFE_IDS); thumbnails only")
    ap.add_argument("--categories", type=Path, default=HERE / "data/categories.tsv")
    ap.add_argument("--synonyms", type=Path, default=HERE / "data/synonyms.tsv")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--report", type=Path, help="build report (filter counts; keep it out of the site) / pick-sprites output")
    ap.add_argument("--min-phrase-captions", type=int, default=3)
    ap.add_argument("--min-phrase-designs", type=int, default=2)
    ap.add_argument("--thumb-min-designs", type=int, default=4)
    ap.add_argument("--thumb-max-entries", type=int, default=3200)
    ap.add_argument("--chunk", type=int, default=250)
    args = ap.parse_args(argv)

    flt = Filters(args.filters)
    if not args.filters:
        log("warning: no --filters given; no content filtering")
    thumbs_wanted = bool(args.sprites) or args.command == "pick-sprites"
    safe_ids = read_safe_ids(args.safe_ids or default_safe_ids()) if thumbs_wanted else None
    recs = load_records(args, flt, safe_ids)
    if thumbs_wanted:
        log(f"{sum(r['safe'] for r in recs)} of {len(recs)} pack rows are on the image allow-list")
    lem, forms = count_all(recs, flt)
    cats_tsv = read_categories(args.categories)

    if args.command == "terms":
        df = collections.Counter()
        for r in recs:
            df.update({w for s in r["segs"] for w in s})
        phrases, _ = make_entries(recs, lem, forms, cats_tsv, flt, args.min_phrase_captions, args.min_phrase_designs)
        out = args.out / "terms.tsv"
        with open(out, "w") as f:
            for w, c in df.most_common():
                f.write(f"{w}\t{c}\n")
            for g in phrases:
                f.write(f"{' '.join(g)}\t0\n")
        log("wrote", out)
        return

    phrases, cat_of = make_entries(recs, lem, forms, cats_tsv, flt, args.min_phrase_captions, args.min_phrase_designs)
    lexmap = lexicon.lexicon_map()
    lexmap_terms = {" ".join(lem.get(w, w) for w in t.split()) for t in lexmap}

    # --- entry list ---
    df = collections.Counter()
    for r in recs:
        df.update({w for s in r["segs"] for w in s})
    terms = {}
    dropped = collections.Counter()
    for w in sorted(df):
        if w.isdigit() or (len(w) == 1 and w not in ("a", "i")):
            dropped["numbers / single letters"] += 1
            continue
        if w in flt.entry_block:
            dropped["blocked word"] += 1
            continue
        c = cats_tsv.get(w)
        if c and c[1] == "drop":
            dropped["dropped in categorisation"] += 1
            continue
        terms[w] = len(terms)
    phrases = {g: v for g, v in phrases.items() if not any(w in flt.entry_block or w not in terms for w in g)}
    for g in sorted(phrases):
        name = " ".join(g)
        if name not in terms:
            terms[name] = len(terms)
    names = list(terms)
    log(f"{len(names)} candidate entries; dropped {dict(dropped)}")

    X = build_matrix(recs, terms, phrases).tocsc()
    gnames = ["krea", "azyg0s"] + (["other"] if args.older_sources else [])
    groups = np.array([gnames.index(r["group"]) for r in recs])
    from scipy import sparse
    G = sparse.csr_matrix((np.ones(len(recs), np.float32), (groups, np.arange(len(recs)))), shape=(len(gnames), len(recs)))
    gcount = np.asarray((G @ X).todense()).astype(np.int64)          # groups x V
    design_ids = {}
    dcol = np.array([design_ids.setdefault(r["design"], len(design_ids)) for r in recs])
    Dm = sparse.csr_matrix((np.ones(len(recs), np.float32), (dcol, np.arange(len(recs)))), shape=(len(design_ids), len(recs)))
    dcount = np.asarray(((Dm @ X) > 0).sum(axis=0)).ravel().astype(np.int64)
    caps = gcount.sum(0)
    alive = np.where(caps > 0)[0]
    log(f"{len(alive)} entries with data")

    # --- categories ---
    def head_cat(term):
        ws = term.split()
        return cat_of(ws[-1])
    cats, methods = {}, {}
    for j in alive:
        t = names[j]
        c, m = assign(t, cat_of, cats_tsv, lexmap_terms, head_cat)
        c = [x for x in c if x in lexicon.LEAF_IDS] or ["Other/Uncategorised"]
        cats[j], methods[j] = c, m

    # --- order, neighbours, combos ---
    order = sorted(alive, key=lambda j: (-caps[j], names[j]))
    rank = {j: k for k, j in enumerate(order)}
    grammar = {j for j in alive if cats[j][0] == "Grammar/Function words"}
    Xr = X.tocsr()
    N = len(recs)
    colsum = np.asarray(X.sum(axis=0)).ravel()
    eligible = np.zeros(len(names), bool)
    eligible[[j for j in alive if j not in grammar and colsum[j] >= 5]] = True
    word_sets = {j: set(names[j].split()) for j in alive}
    comp = np.zeros(len(names), bool)       # very common framing words are left out of other entries' neighbours
    comp[[j for j in alive if cats[j][0] in ("Composition/View", "Composition/Facing & direction", "Composition/Count & quantity")
          or colsum[j] > 0.2 * N]] = True
    neighbours = {}
    log("neighbours")
    for b in range(0, len(order), 1500):
        block = order[b:b + 1500]
        C = (X[:, block].T @ X).tocsr()
        for r_i, j in enumerate(block):
            row = C.getrow(r_i)
            idx, val = row.indices, row.data
            m = eligible[idx] & (val >= 3)
            idx, val = idx[m], val[m]
            if not len(idx):
                neighbours[j] = []
                continue
            lift = val * N / (colsum[j] * colsum[idx])
            score = np.sqrt(val) * np.log(np.maximum(lift, 1e-9))
            score[lift < 1.5] = -1
            if not comp[j]:
                score[comp[idx]] = -1
            top, used = [], set(word_sets[j])
            for k in np.argsort(-score):
                v = int(idx[k])
                if v == j or score[k] <= 0 or (used & word_sets.get(v, set())):
                    continue
                top.append([names[v], int(val[k])])
                used |= word_sets.get(v, set())
                if len(top) >= 10:
                    break
            neighbours[j] = top
    log("combos")
    unis = {names[j] for j in alive if " " not in names[j] and j not in grammar}
    before, after = bigram_combos(recs, lexicon.STOPWORDS, unis)

    # --- tokenizer ---
    tok = load_tokenizer(args.tokenizer) if args.tokenizer else None
    remap = load_remap(args.prism) if args.prism else None
    unk_id = tok.token_to_id("<unk>") if tok else 3

    # --- thumbnails ---
    thumbs = {}
    if thumbs_wanted:
        picks = pick_thumbs([j for j in order if cats[j][0].split("/")[0] not in ("Grammar",)], X, recs, flt,
                            args.thumb_min_designs, args.thumb_max_entries, names)
        if args.command == "pick-sprites":
            sids = sorted({recs[i]["sid"] for v in picks.values() for i in v})
            out = args.report or Path("sprite_ids.txt")
            out.write_text("\n".join(map(str, sids)) + "\n")
            log(f"{len(sids)} sprite ids for {len(picks)} entries -> {out}")
            return
        thumbs = render_sheets(picks, recs, args.sprites, args.out / "thumbs", rank)
        log(f"thumbnails for {len(thumbs)} entries")

    # --- write ---
    leaf_list = [cid for *_, cid in lexicon.leaves()]
    leaf_idx = {c: k for k, c in enumerate(leaf_list)}
    method_list = ["lexicon", "llm-assisted", "wordnet", "rule", "head word", "manual", "none"]
    data = args.out / "data"
    (data / "d").mkdir(parents=True, exist_ok=True)
    for old in (data / "d").glob("*.json"):
        old.unlink()
    idx_cols = {k: [] for k in ("t", "c", "a", "n", "d", "f", "v")}
    chunks = collections.defaultdict(dict)
    leaf_counts = collections.Counter()
    stats = collections.Counter()
    for k, j in enumerate(order):
        t = names[j]
        flags = 0
        if " " in t:
            flags |= 16
        src = [int(x) for x in gcount[:, j]]
        tokd = None
        if tok:
            enc = tok.encode(" " + t, add_special_tokens=False)
            ids = list(enc.ids)
            words = t.split()
            per_word = [len(tok.encode(" " + w, add_special_tokens=False).ids) for w in words]
            pu = prism_unknown(ids, remap, unk_id)
            if max(per_word) >= 3:
                flags |= 2
            if pu:
                flags |= 4
            tokd = {"p": list(enc.tokens), "i": ids, "w": per_word, "u": pu}
        vs = [w for w, _ in forms.get(t, {}).most_common() if w != t] if " " not in t else []
        idx_cols["t"].append(t)
        idx_cols["c"].append(leaf_idx[cats[j][0]])
        idx_cols["a"].append([leaf_idx[c] for c in cats[j][1:]] or 0)
        idx_cols["n"].append(int(caps[j]))
        idx_cols["d"].append(int(dcount[j]))
        idx_cols["f"].append(flags)
        idx_cols["v"].append(vs[:4] or 0)
        for c in cats[j]:
            leaf_counts[c] += 1
        stats["entries"] += 1
        stats["phrases"] += bool(flags & 16)
        stats["methods:" + methods[j]] += 1
        rows = X.indices[X.indptr[j]:X.indptr[j + 1]]
        ex = pick_examples(t, rows, recs, flt)
        det = {
            "m": method_list.index(methods[j]) if methods[j] in method_list else len(method_list) - 1,
            "s": src,
            "e": [recs[i]["text"] for i in ex],
            "nb": neighbours.get(j, []),
        }
        if " " not in t:
            det["b"] = [[w, c] for w, c in before.get(t, collections.Counter()).most_common(12) if c >= 3 and w not in flt.entry_block][:8]
            det["af"] = [[w, c] for w, c in after.get(t, collections.Counter()).most_common(12) if c >= 3 and w not in flt.entry_block][:8]
        if tokd:
            det["tk"] = tokd
        if j in thumbs:
            det["th"] = thumbs[j]
        chunks[k // args.chunk][t] = det
    for ck, d in chunks.items():
        (data / "d" / f"{ck}.json").write_text(json.dumps(d, separators=(",", ":"), ensure_ascii=False))
    (data / "index.json").write_text(json.dumps(idx_cols, separators=(",", ":"), ensure_ascii=False))

    tree = []
    for sec, tops in lexicon.TREE.items():
        tree.append({"s": sec, "tops": [{"t": top, "leaves": [{"l": leaf, "i": leaf_idx[f"{top}/{leaf}"],
                                                               "n": leaf_counts[f"{top}/{leaf}"]} for leaf in ls]}
                                         for top, ls in tops.items()]})
    meta = {
        "model": args.model,
        "built": time.strftime("%Y-%m-%d"),
        "groups": [GROUP_LABELS[g] for g in gnames],
        "leaves": leaf_list,
        "tree": tree,
        "methods": method_list,
        "chunk": args.chunk,
        "thumbs": {"cols": THUMB_COLS, "rows": THUMB_ROWS, "per": THUMB_PER, "size": 32},
        "totals": {"captions": len(recs), "designs": len(design_ids),
                   "entries": stats["entries"], "phrases": stats["phrases"]},
        "rareBelow": 20,
    }
    (data / "meta.json").write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False))
    if remap is not None:
        log(f"prism_keep.bin: {write_prism_keep(remap, unk_id, data / 'prism_keep.bin')} rows")
    syn = {}
    if args.synonyms.exists():
        known = set(idx_cols["t"])
        for line in args.synonyms.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            w, *alts = line.split("\t")
            alts = [a for a in alts if a in known]
            if alts and w not in known:
                syn[w] = alts[:5]
    (data / "syn.json").write_text(json.dumps(syn, separators=(",", ":"), ensure_ascii=False))
    report = {"filters": dict(flt.counts), "dropped_entries": dict(dropped), "stats": dict(stats),
              "leaf_counts": dict(leaf_counts), "thumb_entries": len(thumbs), "synonyms": len(syn)}
    if args.report:
        args.report.write_text(json.dumps(report, indent=1))
    log("done", json.dumps(stats))


if __name__ == "__main__":
    main()
