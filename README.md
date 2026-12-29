<img src="images/logo.png" alt="Solstice logo: a gold pixel-art sun" width="128" align="right">

# Solstice Prompt Library

A searchable library of the words and concepts in the training captions of
[Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art), the pixel-art sprite model, sorted into a category
tree. There is one library per model release (d62-1224 by default, and the d62-1211 beta); pick the model at the
top of the page. A prompt checker shows how a prompt tokenizes and which of its words that model's captions use, so you
can phrase prompts in words the model has seen.

It sits beside the [Solstice Embedding Atlas](https://thalismind.github.io/solstice-embedding-atlas/) and the
[Solstice LoRA Atlas](https://thalismind.github.io/solstice-lora-atlas/).

- **Library:** every word and multi-word phrase (such as *facing left*, *seen from above*, *chain mail*, *polka dot*)
  with how many captions and distinct designs use it, the source mix, example captions, training sprites, the words it
  appears with, common two-word combinations, and how it tokenizes. Search matches whole words, prefixes, plurals and
  close spellings; filter by category, words or phrases, or tokenizer flags; sort by frequency, designs or name.
- **Prompt checker:** paste a prompt (optionally with the `pixel art, 32px, ` prefix that Solstice's `generate.py`
  adds). Each word and phrase is matched to the library: common, rare, or not in the captions, with
  library words you could use instead (WordNet synonyms and broader words, US to UK spellings, close spellings). Below it,
  the token chips from the Embedding Atlas viewer: the T5Gemma tokenizer, the 64-token cut line, unknown and
  byte-fallback tokens, words that split into many pieces, and pieces that the selected model's Prism encoder does
  not keep (Prism v3 for d62-1224, Prism 60M for the d62-1211 beta).
- **Model stats:** a tab with the selected model's training-set figures: sprites per design by source (histogram and
  table), the long tail of large designs, the share of sprites from each source, and the size of the model's Prism
  vocabulary (Prism v3: 50,000 common English words and 32 reserved LoRA trigger tokens).
- **One model at a time:** each release has its own dataset, built from that model's training captions, and the page
  downloads only the chosen one (with a progress bar). Switching models reloads the page with the other dataset.
- **Deep links:** `#model=d62-1211` (any other model than the default), `#word=chain%20mail`, `#q=mush`, `#cat=Animals/Birds`, `#show=phrases`, `#sort=az`,
  `#prompt=red%20mushroom`, `#tab=stats` (the model stats tab; combine with `model=`). Light and dark themes (follows the system, or pick one), works on phones, keyboard accessible.

## Files

| file | what |
|---|---|
| `index.html`, `style.css`, `app.js` | the page (no build step) |
| `tokenizer.js` | loads the tokenizer at runtime and the selected model's Prism vocabulary map, and splits prompts (adapted from the Embedding Atlas viewer) |
| `versions.json` | the model releases, the default, each one's index size (for the progress bar) and the name of its Prism encoder |
| `data/<model>/meta.json` | category tree, totals, source groups, settings |
| `data/<model>/index.json` | every entry: term, category, caption / design counts, flags, other spellings (loaded first) |
| `data/<model>/d/<n>.json` | entry details in chunks of 250, by frequency rank (loaded when an entry is opened) |
| `data/<model>/prism_keep.bin` | that model's Prism vocabulary map for the checker: one bit per Gemma token id (least significant bit first), set when the id has its own row in Prism's embedding table, clear when it maps to the `<unk>` row (32 KB) |
| `data/<model>/stats.json` | sprites-per-design figures for the Model stats tab (written by `stats.py`) |
| `data/<model>/syn.json` | words that the captions do not use -> library words with the same or a broader meaning (loaded by the checker) |
| `data/categories.tsv`, `data/synonyms.tsv` | categorisation and synonym tables the build reads (shared by every model) |
| `thumbs/<model>/s<n>.webp` | 32 px training sprites, four per entry, packed 128 to a sheet (lossless WebP) |
| `build.py`, `lexicon.py`, `categorize.py` | the builder, hand word lists and category tree, and the WordNet pass |
| `stats.py` | counts sprites per design in a model's training pack and writes `data/<model>/stats.json` |

### Loaded at runtime, not in this repo

- `tokenizer.json` and `tokenizer_config.json` from
  [ThalisAI/solstice-prism-60m-t5gemma2b](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b), pinned to the
  revision Solstice's `generate.py` uses (the Prism encoders ship the same tokenizer as T5Gemma 2B, whose own repo is
  gated). These are Gemma model files under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), which is why the
  page fetches them from Hugging Face instead of copying them here. About 33 MB, kept in the browser's Cache Storage.
- Nothing else from Hugging Face: the checker's Prism vocabulary map is `data/<model>/prism_keep.bin`, served with
  the site. It holds no model weights, only which token ids have their own row in that model's Prism table.
- [tokenizers.js](https://github.com/huggingface/tokenizers.js) (`@huggingface/tokenizers`, Apache-2.0), pinned to an
  exact version on jsDelivr and checked against a SHA-384 hash before it runs.

Prompts are tokenized in the browser; nothing typed is sent anywhere. With data saver on, the checker waits for a click
before downloading.

## How it is built

`build.py` reads the Solstice 62M training captions (the full caption of every row in the training pack, the same
strings the text encoders are trained on). Every caption is on a finished Krea or azyg0s sprite in the pack; nothing
else is added. Only safe-for-work captions are used.

1. **Words and phrases.** Captions are lower-cased and split at commas; quoted text (lettering drawn on a sprite) is
   skipped. Plurals merge into their singular when the captions use both (*boots* -> *boot*), except words that are
   plural by nature (*glasses*, *trousers*, *scissors*). Phrases are two- to four-word runs inside one comma segment that
   occur in enough captions and designs and score high on normalised PMI (they mean more than their words), plus hand
   lists (views, facing and pointing directions, colour shades, framing, counts).
2. **Counts.** Captions, distinct designs, and Krea / azyg0s source counts per entry.
3. **Neighbours.** Entries that share captions with an entry more often than chance (lift, weighted by the number of
   shared captions). Very common framing words are left out of other entries' neighbour lists.
4. **Categories.** In order: hand word lists in `lexicon.py`; `data/categories.tsv`, which holds an LLM-assisted pass
   over the frequent words and phrases (each judged from example captions, with fragments and names dropped), then
   rules for hyphenated words (*-shaped*, *-skinned*, colour compounds) and WordNet hypernyms for the rest
   (`categorize.py`); a phrase nobody has categorised takes its last word's category. Each entry card names its method.
5. **Tokenization.** Each entry is tokenized as it appears mid-prompt (after a space) with the T5Gemma tokenizer, and
   pieces outside the vocabulary of that model's Prism encoder are flagged from its `remap` tensor: Prism v3
   (85,895-row table, the same in its 60M and 140M sizes) for d62-1224, Prism 60M (57,785 rows) for the d62-1211 beta.
6. **Examples and thumbnails.** Up to three short example captions and four training sprites per entry, preferring
   Krea and azyg0s and distinct designs. Thumbnails come only from Krea and azyg0s sprites on the safe-tier image
   allow-list (see Rebuilding); words, entries and example captions are not filtered by it.

### Model stats

    python stats.py --model d62-1224 --pack sprites.jsonl [--older-sources]

writes `data/<model>/stats.json` from the model's training pack: every row counts (training and held-out sprites), a
design is the pack's `design` key (the trainer's grouping), and sources are grouped as Krea 2, azyg0s and, for the
d62-1211 beta, older sources.

### Phrase guidelines

A multi-word phrase gets its own entry only if it names a single thing. Phrases that just put separate entries side by
side are dropped, and their words stay as entries of their own. A phrase is dropped by marking it `drop` in
`data/categories.tsv`; a drop there also removes phrases from the hand lists in `lexicon.py`.

**Keep:**
- Single items with a multi-word name that you could easily find in a store catalog or a dictionary, such as
  *hard hat*, *hooded cloak*, *lit candle*, *passion fruit*, *floppy disk* and *great dane*.
- Species, breeds and named creatures, such as *arctic fox*, *orange tabby* and *slime blob*.
- A species or folk plus a class, filed under Fantasy folk & classes, such as *birdfolk archer* and *elf archer*.
- A culture or era plus a role (*roman legionary*), species-role figures (*skeleton warrior*) and beast-headed figures.
- Colour shades and colour pairs (*light brown*, *red and gold*), and whole poses (*leaning forward*, *fist raised*).
- Hand-listed words for steering a prompt: views, facing and pointing directions, framing and counts.

**Drop:**
- A colour or material plus an ordinary thing, such as *leather jacket* (many things are leather, and many things are
  jackets), *steel sword*, *glass bottle* and *green leaf*.
- A descriptor plus a thing, such as *bearded man* ("bearded X" is not a separate role), *battle-worn legionary*
  (that is just *legionary*), *bandage-wrapped cat*, *damaged droid*, *fuzzy kiwi* and *hairy coconut*.
- Two separate things, such as *black-haired space marine* and *meatball with red lingonberry*.
- A gender or a piece of clothing plus a role, and a *fantasy* or *sci-fi* prefix.
- Fragments that cut a longer name in half, such as *maroon passion* (from *maroon passion fruit*), *a-frame sandwich*
  (from *a-frame sandwich board*) and *juggling three*.

A phrase that names one thing but sits in the wrong category is moved to the right one: *moscow mule* goes under
Drinks, and *tarantula hawk*, a wasp, goes under Insects & bugs.

### Rebuilding

Run from the Solstice training repo's Python environment (numpy, scipy, Pillow, tokenizers):

    python build.py build --model d62-1224 --pack sprites.jsonl --filters site_filters.json \
        --tokenizer tokenizer.json --prism model.safetensors --sprites sprites.npz --out site-d62-1224 --report report.json

Copy `site-<model>/data/*` to `data/<model>/` and `site-<model>/thumbs/*` to `thumbs/<model>/`, then add the model to
`versions.json` with `indexBytes` set to the size of its `index.json` and `prism` set to the name of its Prism encoder. A new release is one more build and one more
line there; the other models' files do not change.

- `--pack` is the training caption file (`id`, `design`, `source`, `cell` and optionally `row` per line), `--filters`
  the content filter lists kept with the training data. Each caption is the full caption as the trainer builds it: the
  design `row`, then the sprite's `cell` line if it adds words (the row is left off when the cell already contains it).
  Each model's pack is its own training pack, with every full caption checked against that run's training string set. `--older-sources` is for a pack that still holds sprites from older sources (the
  d62-1211 beta); without it, a source other than Krea or azyg0s stops the build.
- `--tokenizer` is the Prism 60M repo's `tokenizer.json` at the pinned revision. `--prism` is a safetensors file
  holding that model's Prism `remap` tensor: the Prism 60M repo's `model.safetensors` for the d62-1211 beta, and Prism
  v3's `model.safetensors` (85,895 rows; the 60M and 140M sizes share one remap) for d62-1224.
- Thumbnails: `python build.py pick-sprites <same inputs> --report sprite_ids.txt` lists the sprites it wants; cut
  them from the training pack into an npz with `ids`, `index` (palette indices, 0 = transparent) and `palette`, and pass
  it as `--sprites`.
- Thumbnail sprites must be on the safe-tier image allow-list: `safe_image_ids.txt` (one sprite id per line) next to
  `build.py`, or `$SOLSTICE_SAFE_IDS`, or `--safe-ids FILE`. Without it the thumbnail steps stop. Generate it in the
  training repo with `python3 scripts/release/safe_image_ids.py`. It allows G/PG-rated sprites only and leaves out any
  sprite whose caption or design shows nudity. GitHub is SFW: look at every sheet by eye, zoomed in, before you push.
  Add any sprite that shows nudity to the training repo's `config/ratings/image_deny_by_eye.txt`, regenerate the list
  and rebuild. The list gates images only, never words.
- `--report` writes build statistics; keep it out of the site folder.

New words get a category from the hand lists, `data/categories.tsv`, or their phrase head; anything else shows as
Uncategorised until `categorize.py` (needs `nltk` with WordNet) and, for frequent words, another review pass add it:

    python build.py terms <same inputs> --out /tmp        # writes /tmp/terms.tsv
    python categorize.py /tmp/terms.tsv data/categories.tsv
    python categorize.py synonyms /tmp/terms.tsv data/synonyms.tsv

Then serve locally and check the page:

    python3 -m http.server 8000      # open http://localhost:8000/

All URLs are relative, so the page works from any path, including `https://<user>.github.io/<repo>/`.

## Publishing on GitHub Pages

Deploy from a branch: **Settings > Pages > Build and deployment**, source *Deploy from a branch*, `main`, `/ (root)`.
`.nojekyll` makes Pages serve the files as they are.

## License

Site code and data files: Apache-2.0, see [LICENSE](LICENSE). The tokenizer files are not part of this repo; they are
loaded from Hugging Face under the Gemma Terms of Use. WordNet-derived synonym and category
data: [WordNet licence](https://wordnet.princeton.edu/license-and-commercial-use) (Princeton University).
