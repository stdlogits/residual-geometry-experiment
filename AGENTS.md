# AGENTS.md

Notes for coding agents and contributors. [README.md](README.md) is the overview and [docs/findings.md](docs/findings.md)
the results (§21, §22, §27); read the findings before making a claim about what the lenses miss.

## Boundaries

- A standalone repository (`stdlogits/residual-geometry-experiment`), checked out beside a checkout of neuron-lens
  (its sibling directory, `../neuron-lens`). It depends on the
  [neuron-lens](https://github.com/stdlogits/neuron-lens) package for the lenses, the residual's metric, the activation
  corpora and the catalogs (`neuron_lens.catalog`, from that checkout's local copy), never on its scripts. Do not import
  other experiments or read their runtime artifacts.
- §21, §22 and §27 keep neuron-lens's global section numbers: its code, figures and Hub cards cite "findings §N", and
  its findings index says these sections live here. A new result folds into its section or takes the next free number
  of that index, never a reused one. Findings record what was measured (setup, results with controls, limits), without
  dates, run costs or earlier versions.
- The scripts read the lenses of record (`neuron_lens.arch.fits`), so a rerun after neuron-lens refits a lens reads the
  new one: rerun the sections that depend on it together, and record the change in the findings.
- One chain of outputs: `sectors.py profile` writes the sectors every other script cuts by
  (`data/summary/sectors_profile_<model>.json`); `unit_match.py` imports `illuminate.py` and reads `key_transfer.py`'s
  facts and keys.
- Compact results in `data/summary/`; everything else under `data/` is ignored. `data/jperp/`, `data/dark_blocks/`,
  `data/ica/` and `data/align/` hold exploratory work outside the findings (the doubly dark sector, the J-orthogonal
  reads, held-out ICA inside the core, a Qwen3-4B to 8B lens alignment): untracked scripts and outputs, some with paths
  into a neuron-lens checkout or to scratch directories that no longer exist.
- README, docs and comments name people only by the credit handles, and no hosts, machines or local paths: the
  repository may be published.

## Runtime

Scripts run from the repository root. Models run in their half dtype with fp32 statistics; `dark_sector.py` needs CUDA,
the others take CUDA, else MPS. One GPU process per GPU; on a shared machine a job you didn't start isn't yours to stop or
run beside. `unit_match.py acts` writes about 18 GB (`data/unit_match/acts.pt`), which `corr` and `translate` read.
