# residual-geometry-experiment

What the lenses leave unread in the residual stream, and how its coordinates divide what they read. Qwen3-8B's dark
sector (the part of each layer's residual the R-lens barely reads) and what removing it breaks; the coordinate sectors
where the R-lens and the S-lens read the residual in Qwen3-8B and Gemma 4 12B, and which of them carries a factual key
from one model to the other; and Gemma 4's and Qwen3-8B's units matched across the two families by where they fire. Built
on [neuron-lens](https://github.com/stdlogits/neuron-lens): its lenses, its catalogs and its activation corpora.

The findings are [docs/findings.md](docs/findings.md), under the section numbers neuron-lens's findings cite (§21, §22
and §27). Read them before making a claim.

## Findings

**21. The dark sector.** At each layer of Qwen3-8B a few directions carry 90% of what the R-lens reads from the layer's
neurons (60-200 of 4,096 at L0-L3); the rest, the dark sector, holds 87-95% of the residual early and 71-81% at L4-L15.
Removing one layer's dark sector moves the predictions 300-5,700 times more than the lens predicts, and breaks something
different at each depth: word forms, the kind of document and syntax early, facts and the use of context in the middle,
the pieces that finish a word late. Yet what two prompts differ in (which country, the answer's language, story or
small talk) moves with the bright sector from L4-L12, and the dark part of the difference changes nothing: the dark
sector likely holds what prompts share. About 3,000 directions are quieter than chance to both lenses, and this doubly
dark sector carries a half to two thirds of the dark sector's cost
([§21](docs/findings.md#21-the-dark-sector-what-the-r-lens-barely-reads)).

**22. Coordinate sectors.** In Qwen3-8B, Gemma 4 and Olmicro-2.7B, as Briggs (2026) found in a larger Gemma, the R-lens
reads the residual mostly off a block of its raw coordinates: the top 11% carry 0.69-0.97 of the readout through the
middle layers, against 0.17-0.33 for the best 11% of a random basis, and the layers' writes avoid them. Inside the block the
features are rotated, so single coordinates are not units. Where the R-lens's block meets the S-lens's lies a
persistent core of 128-365 coordinates; removing it at L8-L12 adds 3 nats a token and dissolves the text into function
words. In Olmicro the core passes Briggs's tests of a held token block: patched in from another sentence, it alone
decides which word the model copies, through L4-L17. It does so stored loud and shielded by the norms on the
sublayers' outputs, not stored quiet. Late, the prediction moves to the remaining coordinates and spreads over them. Per-coordinate scales set the
layout (the residual's in Qwen, the norms' weights in Gemma and Olmicro): units read and write the sectors near chance, apart from
a few sink, duplicate-token and spelling units. Swapped between the two models as in Plato's Key, a factual prompt's
subject key transfers in 0.54-0.57 of swaps once the map is fitted in each model's metric frame (in raw coordinates it
fails into Gemma). It rides on the coordinates outside the lenses' blocks, spread over most of them within a few
hundred directions; the core carries it only for one-token subjects
([§22](docs/findings.md#22-coordinate-sectors-where-the-residual-keeps-what-the-lenses-read)).

**27. Units across families.** Both catalogs ran the same documents, so Gemma 4's and Qwen3-8B's poles can be matched
by where they fire hardest, with no map. A Gemma pole's top firings coincide with a Qwen pole's far past chance at every
depth (11-62% of a layer's poles have a confident partner, against 0.06% or less for a shifted null), 119,352 pairs are
each other's best partner, and their depths line up: Gemma's first fourteen layers meet Qwen's first six, then the two
run a layer for a layer. Over ordinary text the pairs move together weakly (median ρ 0.10, 22% above 0.3): what they
share is their tails. A rotation fitted on the two residuals carries Gemma's content into Qwen's lens, Gemma's mid-depth
d reading better there than in either model's own, but leaves the matched units unaligned; a rotation fitted on the
units aligns them and carries no states, and sending the units' activity through their partners carries less than the
state map does. Exploratory ([§27](docs/findings.md#27-units-across-families-matched-by-where-they-fire)).

## Layout

- `scripts/dark_sector.py` (§21): the bright and dark sectors of each layer's R-lens readout, and what ablating,
  patching or keeping each does to Qwen3-8B (`trace`, `bands`, `comprehend`, `patch`, `middle`, `far`, `soft`, `span`,
  `sparse`; `--doubly` for the sector both lenses barely read).
- `scripts/sectors.py` (§22): the coordinate sectors (`profile`, which the other scripts read as
  `data/summary/sectors_profile_<model>.json`), inside the top coordinates (`basis`), Briggs's held-block tests on the
  core (`held`), single coordinates read by eye (`coords`, with `scripts/coords_page.py` for the page), the sectors'
  unions ablated (`unions`), along depth (`depth`, `late`), and the units that read and write them (`units`).
- `scripts/key_transfer.py` (§22): a factual prompt's subject key swapped within each model and between them, cut by
  sector (`facts`, then `swap`, `frames`, `split`, `landing`, `sparse`).
- `scripts/illuminate.py` (§27): both models' residuals at the positions where their tokenizers agree (`collect`), and
  each part of one model's residual read through the other's lens after a fitted map (`analyze`).
- `scripts/unit_match.py` (§27): poles matched by shared top firings, the maps scored by the units they match,
  rotations fitted on the matches, the pairs' activations and their translation (`match`, `show`, `maps`, `unitmap`,
  `acts`, `corr`, `translate`). It imports `illuminate.py` and reads `key_transfer.py`'s facts and keys.
- `scripts/figures.py` (§22): the coordinate sectors along depth, drawn from `data/summary/` alone into
  [docs/figures/](docs/figures/README.md): each sector's size, readout, energy, token share and persistence by layer,
  every coordinate's sector at every layer, the sets' overlap between layers, Qwen3-8B's removal costs, and the
  held-block tests.
- `data/summary/`: the compact outputs the findings cite. Bulk outputs go to `data/key_transfer/`, `data/illuminate/`
  and `data/unit_match/`, and are not tracked.

## Running

Python 3.12 or later, with a [neuron-lens](https://github.com/stdlogits/neuron-lens) checkout beside this one, installed
editable, and in it the activation corpora (`data/corpus/`) and, for the parts that read units, local copies of Qwen3-8B's
and Gemma 4 12B's catalogs (`data/catalog/<model>/`, from the
[`stdlogits/neuron-lens`](https://huggingface.co/datasets/stdlogits/neuron-lens) dataset).

```bash
uv pip install -e ../neuron-lens
uv pip install -r pyproject.toml
```

Scripts run from this repository's root. `NEURON_LENS_MODEL` picks the model for `dark_sector.py` (Qwen3-8B) and
`sectors.py` (Qwen3-8B, `google/gemma-4-12B` or `allenai/Olmicro-2.7B-base`); the cross-model scripts load both. Models run in their half dtype,
statistics in fp32; `dark_sector.py` needs CUDA, the others use CUDA, else MPS.

```bash
python scripts/dark_sector.py trace                                          # §21; and bands, comprehend, patch, ...
python scripts/sectors.py profile                                            # §22, Qwen3-8B; then basis, units, ...
NEURON_LENS_MODEL=google/gemma-4-12B python scripts/sectors.py profile       # §22, Gemma 4 12B
NEURON_LENS_MODEL=allenai/Olmicro-2.7B-base python scripts/sectors.py held   # §22, after its profile
NEURON_LENS_MODEL=google/gemma-4-12B python scripts/sectors.py coords      # §22; then scripts/coords_page.py
python scripts/key_transfer.py facts                                         # §22; then swap --recipient qwen|gemma, ...
python scripts/illuminate.py collect                                         # §27; then analyze
python scripts/unit_match.py match                                           # §27; then maps, unitmap, acts, corr, ...
python scripts/figures.py                                                    # §22's figures, from data/summary/
```

`key_transfer.py`, `illuminate.py` and `unit_match.py` read `sectors_profile_<model>.json` for both models, so `sectors.py
profile` runs first. Each script's docstring lists its parts and what they write.

## Depends on

- The `neuron_lens` package: the lenses of record (`neuron_lens.arch.fits`: local fits when present, else the release,
  [`stdlogits/rs-lenses`](https://huggingface.co/stdlogits/rs-lenses)), the residual's metric, the activation corpora,
  the kept tokens, the catalogs' tables, and named weights read without loading a model.
- Models from the Hugging Face Hub: Qwen3-8B and Gemma 4 12B; CounterFact (`NeelNanda/counterfact-tracing`) for the
  facts.

## Credits

By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree), with Claude. The code is
[MIT](LICENSE).
