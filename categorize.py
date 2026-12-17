#!/usr/bin/env python3
"""Rule and WordNet pass for words that ``lexicon.py`` does not list.

    python categorize.py terms.tsv data/categories.tsv     # terms.tsv: term<TAB>captions (written by build.py --terms)

Needs ``nltk`` with the WordNet corpus (``python -m nltk.downloader wordnet``). Rows already in data/categories.tsv with
method ``llm`` or ``manual`` are kept; only ``rule`` / ``wordnet`` rows are recomputed. build.py does not need nltk.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import lexicon

NUMBERS = set("one two three four five six seven eight nine ten eleven twelve twenty hundred single double triple multi many".split())
COLOURISH = set(lexicon._COLOURS_BASIC.split()) | set(lexicon._COLOUR_SHADES) | set(lexicon._COLOUR_MODS.split())

# WordNet anchors: synset name -> leaf. Checked in order against the hypernym closure of a word's first noun senses.
ANCHORS = [
    ("dinosaur.n.01", "Animals/Dinosaurs & prehistoric"),
    ("bird.n.01", "Animals/Birds"),
    ("fish.n.01", "Animals/Fish & sea life"), ("aquatic_mammal.n.01", "Animals/Fish & sea life"),
    ("crustacean.n.01", "Animals/Fish & sea life"), ("mollusk.n.01", "Animals/Fish & sea life"),
    ("cnidarian.n.01", "Animals/Fish & sea life"), ("echinoderm.n.01", "Animals/Fish & sea life"),
    ("reptile.n.01", "Animals/Reptiles & amphibians"), ("amphibian.n.03", "Animals/Reptiles & amphibians"),
    ("insect.n.01", "Animals/Insects & bugs"), ("arachnid.n.01", "Animals/Insects & bugs"), ("arthropod.n.01", "Animals/Insects & bugs"),
    ("worm.n.01", "Animals/Insects & bugs"),
    ("mammal.n.01", "Animals/Mammals"),
    ("demon.n.02", "Creatures/Demons & fiends"), ("devil.n.02", "Creatures/Demons & fiends"), ("fiend.n.01", "Creatures/Demons & fiends"),
    ("ghost.n.01", "Creatures/Undead & spirits"), ("spirit.n.04", "Creatures/Undead & spirits"), ("zombie.n.03", "Creatures/Undead & spirits"),
    ("robot.n.01", "Creatures/Aliens & robots"), ("extraterrestrial_being.n.01", "Creatures/Aliens & robots"),
    ("mythical_monster.n.01", "Creatures/Monsters & mythic beasts"), ("monster.n.04", "Creatures/Monsters & mythic beasts"),
    ("imaginary_being.n.01", "People/Fantasy folk & classes"),
    ("animal.n.01", "Animals/Mammals"),
    ("body_part.n.01", "Animals/Animal parts"),
    ("person.n.01", "People/Roles & professions"),
    ("tree.n.01", "Plants/Trees & shrubs"), ("shrub.n.01", "Plants/Trees & shrubs"),
    ("fungus.n.01", "Plants/Fungi"),
    ("flower.n.01", "Plants/Flowers"), ("flower.n.02", "Plants/Flowers"),
    ("plant_organ.n.01", "Plants/Plant parts"), ("plant_part.n.01", "Plants/Plant parts"),
    ("edible_fruit.n.01", "Food & drink/Fruit & nuts"), ("edible_nut.n.01", "Food & drink/Fruit & nuts"),
    ("vegetable.n.01", "Food & drink/Vegetables"),
    ("baked_goods.n.01", "Food & drink/Bread, baking & sweets"), ("dessert.n.01", "Food & drink/Bread, baking & sweets"),
    ("sweet.n.03", "Food & drink/Bread, baking & sweets"), ("candy.n.01", "Food & drink/Bread, baking & sweets"),
    ("beverage.n.01", "Food & drink/Drinks"),
    ("dish.n.02", "Food & drink/Dishes & meals"), ("meal.n.01", "Food & drink/Dishes & meals"),
    ("meat.n.01", "Food & drink/Ingredients & pantry"), ("dairy_product.n.01", "Food & drink/Ingredients & pantry"),
    ("flavorer.n.01", "Food & drink/Ingredients & pantry"), ("foodstuff.n.02", "Food & drink/Ingredients & pantry"),
    ("food.n.01", "Food & drink/Dishes & meals"), ("food.n.02", "Food & drink/Dishes & meals"),
    ("herb.n.01", "Plants/Plants, herbs & grasses"), ("vascular_plant.n.01", "Plants/Plants, herbs & grasses"),
    ("plant.n.02", "Plants/Plants, herbs & grasses"),
    ("armor.n.01", "Objects/Armour & shields"), ("body_armor.n.01", "Objects/Armour & shields"), ("shield.n.02", "Objects/Armour & shields"),
    ("weapon.n.01", "Objects/Weapons"), ("projectile.n.01", "Objects/Weapons"), ("ammunition.n.01", "Objects/Weapons"),
    ("headdress.n.01", "Clothing/Headwear"),
    ("footwear.n.01", "Clothing/Footwear"), ("footwear.n.02", "Clothing/Footwear"),
    ("jewelry.n.01", "Objects/Jewellery & gems"), ("gem.n.02", "Objects/Jewellery & gems"), ("jewel.n.01", "Objects/Jewellery & gems"),
    ("garment.n.01", "Clothing/Clothing"), ("clothing.n.01", "Clothing/Clothing"),
    ("accessory.n.01", "Clothing/Accessories & bags"), ("bag.n.04", "Clothing/Accessories & bags"),
    ("musical_instrument.n.01", "Objects/Music"),
    ("aircraft.n.01", "Vehicles/Aircraft & spacecraft"), ("spacecraft.n.01", "Vehicles/Aircraft & spacecraft"),
    ("vessel.n.02", "Vehicles/Watercraft"), ("boat.n.01", "Vehicles/Watercraft"),
    ("vehicle.n.01", "Vehicles/Land vehicles"),
    ("toy.n.01", "Objects/Toys, games & sports"), ("game_equipment.n.01", "Objects/Toys, games & sports"),
    ("sports_equipment.n.01", "Objects/Toys, games & sports"),
    ("coin.n.01", "Objects/Treasure, money & keys"), ("money.n.01", "Objects/Treasure, money & keys"), ("key.n.01", "Objects/Treasure, money & keys"),
    ("lamp.n.01", "Objects/Lighting & fire"), ("candle.n.01", "Objects/Lighting & fire"), ("source_of_illumination.n.01", "Objects/Lighting & fire"),
    ("medical_instrument.n.01", "Objects/Medical & science"), ("drug.n.01", "Objects/Medical & science"),
    ("scientific_instrument.n.01", "Objects/Medical & science"),
    ("book.n.01", "Objects/Books, stationery & office"), ("writing_implement.n.01", "Objects/Books, stationery & office"),
    ("stationery.n.01", "Objects/Books, stationery & office"),
    ("kitchen_utensil.n.01", "Objects/Kitchen & tableware"), ("tableware.n.01", "Objects/Kitchen & tableware"),
    ("cutlery.n.02", "Objects/Kitchen & tableware"), ("cooking_utensil.n.01", "Objects/Kitchen & tableware"),
    ("furniture.n.01", "Objects/Furniture & household"), ("furnishing.n.02", "Objects/Furniture & household"),
    ("home_appliance.n.01", "Objects/Electronics & machines"), ("electronic_equipment.n.01", "Objects/Electronics & machines"),
    ("electrical_device.n.01", "Objects/Electronics & machines"), ("machine.n.01", "Objects/Electronics & machines"),
    ("computer.n.01", "Objects/Electronics & machines"),
    ("hand_tool.n.01", "Objects/Tools & hardware"), ("tool.n.01", "Objects/Tools & hardware"), ("fastener.n.02", "Objects/Tools & hardware"),
    ("hardware.n.02", "Objects/Tools & hardware"),
    ("container.n.01", "Objects/Containers & storage"),
    ("flag.n.01", "Objects/Signs, flags & decorations"), ("sign.n.02", "Objects/Signs, flags & decorations"),
    ("decoration.n.01", "Objects/Signs, flags & decorations"), ("emblem.n.02", "Symbols & UI/Icons, symbols & UI"),
    ("symbol.n.01", "Symbols & UI/Icons, symbols & UI"), ("character.n.08", "Symbols & UI/Text, letters & numbers"),
    ("building.n.01", "Places/Buildings & structures"), ("housing.n.01", "Places/Buildings & structures"),
    ("structure.n.01", "Places/Buildings & structures"),
    ("geological_formation.n.01", "Places/Landscape & terrain"), ("body_of_water.n.01", "Places/Landscape & terrain"),
    ("land.n.04", "Places/Landscape & terrain"), ("location.n.01", "Places/Landscape & terrain"),
    ("celestial_body.n.01", "Nature & sky/Sky, space & weather"), ("atmospheric_phenomenon.n.01", "Nature & sky/Sky, space & weather"),
    ("weather.n.01", "Nature & sky/Sky, space & weather"),
    ("fire.n.01", "Nature & sky/Elements & effects"), ("flame.n.01", "Nature & sky/Elements & effects"),
    ("mineral.n.01", "Nature & sky/Rocks & minerals"), ("rock.n.02", "Nature & sky/Rocks & minerals"),
    ("chromatic_color.n.01", "Colour/Shades & tones"), ("color.n.01", "Colour/Shades & tones"),
    ("shape.n.02", "Look/Shape & form"), ("pattern.n.01", "Look/Pattern & texture"),
    ("fabric.n.01", "Look/Material"), ("material.n.01", "Look/Material"),
    ("feeling.n.01", "Look/Mood & expression"), ("facial_expression.n.01", "Look/Mood & expression"),
    ("part.n.02", "Parts & details/Parts & details"), ("surface.n.01", "Parts & details/Parts & details"),
    ("covering.n.02", "Parts & details/Parts & details"), ("device.n.01", "Objects/Other objects"),
    ("artifact.n.01", "Objects/Other objects"),
]
ACTION_VERBS = {"verb.motion", "verb.contact", "verb.body", "verb.competition", "verb.consumption", "verb.creation",
                "verb.perception", "verb.communication"}


def rule(term: str):
    """Hyphenated compounds and suffix rules. Returns (cats, method) or None."""
    if "-" not in term:
        return None
    parts = term.split("-")
    first, last = parts[0], parts[-1]
    if last in ("shaped", "like", "shape"):
        return ["Look/Shape & form"], "rule"
    if last in ("style", "styled"):
        return ["Look/Style, era & culture"], "rule"
    if last in ("sized", "size", "length", "long", "wide", "tall", "high"):
        return ["Look/Size & proportion"], "rule"
    if last == "skinned":
        return ["People/Body & appearance"], "rule"
    if last in ("haired", "bearded", "moustached"):
        return ["People/Hair & facial hair"], "rule"
    if first in NUMBERS:
        return ["Composition/Count & quantity"], "rule"
    if first in COLOURISH and last in COLOURISH:
        return ["Colour/Colour compounds"], "rule"
    if first in COLOURISH:
        return ["Colour/Colour compounds"], "rule"
    if last in ("striped", "spotted", "dotted", "speckled", "patterned", "checked", "banded"):
        return ["Look/Pattern & texture"], "rule"
    if last in ("lit", "glowing", "tinted", "polished", "glazed"):
        return ["Look/Light & finish"], "rule"
    return None


def wordnet_cat(term: str, wn):
    word = term.replace(" ", "_")
    syns = wn.synsets(word, pos=wn.NOUN)[:2]
    if not syns and "-" in term:
        syns = wn.synsets(term.split("-")[-1], pos=wn.NOUN)[:1] if term.split("-")[-1].endswith(("er", "ment")) else []
    # prefer the adjective/verb reading when it is clearly the common one
    adj = wn.synsets(word, pos=wn.ADJ) + wn.synsets(word, pos=wn.ADJ_SAT)
    verb = wn.synsets(word, pos=wn.VERB)
    ncount = sum(l.count() for s in syns for l in s.lemmas() if l.name().lower() == word)
    acount = sum(l.count() for s in adj for l in s.lemmas() if l.name().lower() == word)
    if term.endswith("ing") and verb:
        lex = {s.lexname() for s in verb[:2]}
        return (["Composition/Pose & action"] if lex & ACTION_VERBS else ["Look/Other descriptors"]), "wordnet"
    if term.endswith("ed") and (verb or adj) and not syns:
        return ["Look/Other descriptors"], "wordnet"
    if syns and not (adj and acount > ncount):
        for s in syns:
            clos = {s.name()} | {h.name() for h in s.closure(lambda x: x.hypernyms() + x.instance_hypernyms())}
            for anchor, cid in ANCHORS:
                if anchor in clos:
                    return [cid], "wordnet"
    if adj:
        return ["Look/Other descriptors"], "wordnet"
    if verb:
        return ["Composition/Pose & action" if verb[0].lexname() in ACTION_VERBS else "Look/Other descriptors"], "wordnet"
    return None


def main(terms_path: str, out_path: str):
    from nltk.corpus import wordnet as wn
    keep = {}
    out = Path(out_path)
    if out.exists():
        for row in csv.reader(open(out), delimiter="\t"):
            if row and not row[0].startswith("#") and len(row) >= 3 and row[2] in ("llm", "manual", "drop"):
                keep[row[0]] = row
    lex = lexicon.lexicon_map()
    rows = []
    for row in csv.reader(open(terms_path), delimiter="\t"):
        term = row[0]
        if term in keep:
            rows.append(keep.pop(term))
            continue
        if term in lex:
            continue
        r = rule(term) or wordnet_cat(term, wn)
        if r:
            rows.append([term, "|".join(r[0]), r[1]])
    rows += list(keep.values())
    rows.sort()
    with open(out, "w") as f:
        f.write("# term\tcategories (primary first, | separated)\tmethod (rule, wordnet, llm, manual, drop)\n")
        for r in rows:
            f.write("\t".join(r[:3]) + "\n")
    print(f"{len(rows)} rows -> {out}", file=sys.stderr)


def synonyms(terms_path: str, out_path: str, min_count: int = 20):
    """Words the captions do not use -> frequent library words with the same or a broader meaning (WordNet synonyms,
    then hypernyms, then hyponyms), plus US -> UK spellings. Used by the prompt checker's suggestions."""
    from nltk.corpus import wordnet as wn
    freq = {}
    for row in csv.reader(open(terms_path), delimiter="\t"):
        if row and not row[0].startswith("#") and row[1].isdigit():
            freq[row[0]] = int(row[1])
    lib = {w for w, c in freq.items() if c >= min_count}
    out = {}
    for us, uk in lexicon.SPELLING.items():
        if uk in freq and us not in freq:
            out[us] = [uk]
    for lemma in wn.all_lemma_names():
        w = lemma.replace("_", " ")
        if w in freq or not w.replace(" ", "").replace("-", "").isalpha() or len(w) > 18 or w.count(" ") > 1:
            continue
        if not wn.synsets(lemma) or sum(l.count() for l in wn.lemmas(lemma)) < 1:
            continue
        cands = []
        for depth, syns in enumerate(_rings(lemma, wn)):
            got = sorted({l.name().replace("_", " ") for s in syns for l in s.lemmas()} & lib, key=lambda x: -freq[x])
            cands += [g for g in got if g not in cands and g != w and g not in GENERIC]
            if len(cands) >= 3:
                break
        if cands:
            out.setdefault(w, cands[:4])
    with open(out_path, "w") as f:
        f.write("# word not in the captions\tlibrary words with the same or a broader meaning (most frequent first)\n")
        for w in sorted(out):
            f.write("\t".join([w] + out[w]) + "\n")
    print(f"{len(out)} synonym rows -> {out_path}", file=sys.stderr)


GENERIC = {"person", "thing", "object", "machine", "being", "entity", "organism", "artifact", "soul", "unit", "part", "piece",
           "item", "matter", "stuff", "form", "kind", "type", "body", "whole", "group", "set", "device", "structure", "area",
           "place", "point", "line", "act", "state", "quality", "property", "attribute", "relation", "abstraction"}


def _rings(lemma, wn):
    syns = wn.synsets(lemma)[:3]
    yield syns
    hyper = [h for s in syns for h in s.hypernyms() + s.instance_hypernyms()]
    yield hyper
    yield [h for s in hyper for h in s.hypernyms()]
    yield [h for s in syns for h in s.hyponyms()][:30]


if __name__ == "__main__":
    if sys.argv[1] == "synonyms":
        synonyms(*sys.argv[2:4])
    else:
        main(*sys.argv[1:3])
