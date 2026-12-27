# AGENTS.md

Context for working in `stdlogits/residual-geometry-experiment`. [README.md](README.md) gives the overview and
[docs/findings.md](docs/findings.md) records the results (§21, §22, §27).

## Layout and dependencies

- Standalone repository checked out alongside `neuron-lens`. It relies on `relp.adapters` (`decoder_stack`) and the
  reorganized `neuron-lens` package (`neuron_lens.data.{catalog,corpus}`, `neuron_lens.estimator.metric`,
  `neuron_lens.models.{anatomy,arch,weights}`, `neuron_lens.units.mlp`) for lens fits, residual metrics, activation
  corpora, and catalogs.
- §21, §22, and §27 match `neuron-lens`'s global findings index, where code, figures, and Hub cards cite "findings §N".
  New results fold into those sections or take the next unused index number. Findings document measured setups,
  controls, and limits without dates, run costs, or earlier-version logs.
- The scripts read the lenses of record (`neuron_lens.models.arch.fits`), so rerunning after `neuron-lens` refits a
  lens picks up the new fit across dependent sections.
- Output chain: `scripts/sectors.py profile` writes the sector boundaries every other script cuts by
  (`data/summary/sectors_profile_<model>.json`); `scripts/unit_match.py` imports `scripts/illuminate.py` and reads
  `scripts/key_transfer.py`'s facts and keys.
- Compact summaries live in `data/summary/`; everything else under `data/` is gitignored. `data/jperp/`,
  `data/dark_blocks/`, `data/ica/`, and `data/align/` hold untracked exploratory scripts and outputs outside the
  findings.
- Public docs and comments credit `a9lim` and `treetowntree` without hostnames, machines, or local paths.

## Runtime

Scripts run from the repository root with models in their half dtype and fp32 statistics (`dark_sector.py` targets
CUDA; the others support CUDA or MPS). `unit_match.py acts` writes roughly 18 GB (`data/unit_match/acts.pt`), which
`corr` and `translate` read.
