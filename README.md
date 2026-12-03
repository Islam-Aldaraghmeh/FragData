# MAGMA Research

MAGMa fragment candidates for MSnLib spectra, an intensity model that predicts how a
spectrum's intensity is distributed over those candidates, and MS3-based scores that say
which candidate of an MS2 peak the MS3 scans support.

## Layout

```
src/magma_research/       the package (installed in editable mode)
    paths.py              every data and result location, in one place
    data/                 the simple object layer, for exploring: Dataset -> Spectrum -> Peak -> Candidate
    fragments/            layer 1: MSnLib spectra -> MAGMa candidates per peak
        magma/                vendored MAGMa engine from ms-pred (do not edit)
        msnlib.py             Spectrum, parse_dataset, find_spectrum, MSn parent links
        chemistry.py          formulas, exact masses, canonical fragment graphs
        candidates.py         Candidate, Bag, get_candidate_bags, MS3 linkage
        drawing.py            notebook drawings of molecules and candidates
    intensity/            layer 2: candidates -> predicted peak intensities
        examples.py           build the cached MAGMa example of every MS2 spectrum
        raw.py                load the examples, join with MSnLib metadata
        graph.py              root graphs in MAGMa's own atom order
        features.py           feature blocks -> FeatureStore (flat arrays, cached)
        splits.py             molecule- and scaffold-disjoint splits
        metrics.py  baselines.py  model.py  train.py
        workspace.py          Workspace: the loaded dataset; trains and evaluates on it
        experiments.py        registry of configurations + command line
        inference.py  diagnostics.py  plots.py
    ms3/                  layer 3: MS3 scans -> a score per candidate of an MS2 peak
        records.py            a model's validation molecules with their MS2/MS3 records
        mixing.py             PeakMixture, mixing_weights
        bond_score.py         comparison with the ms-pred / GLACIER bond-score heuristic
        attribution.py        batch experiment over all MS3 scans of a peak
        molecule_cache.py     per-molecule result cache
notebooks/                main (the whole pipeline, step by step), 01 intensity model,
                          02 MS3 mixing (sharp), 03 MS3 mixing (soft)
scripts/run_notebook.py   execute a notebook headless and keep its outputs
tests/                    unit tests + a data-free pipeline smoke test
docs/                     reports, next steps, MSnLib statistics, brainstorm figures
data/      (git-ignored)  msnlib/, magma_examples/, cache/
results/   (git-ignored)  runs/ (trained models), figures/, ms3_attribution*/, final_model/
```

A layer imports only from the layers above it: `fragments` knows nothing about models,
`intensity` nothing about MS3. Each sub-package's `__init__.py` describes its modules.

## The objects

For exploring, start with `magma_research.data`:

```python
from magma_research.data import Dataset, plot_spectrum, plot_candidates

d = Dataset("val", n_molecules=100)   # MS2 spectra of 100 random validation molecules (about 10 s)
s = d[0]                              # Spectrum: s.ms_level, s.mz, s.intensity, s.peaks
p = s.peaks[5]                        # Peak: p.mz, p.intensity, p.candidates (MAGMa), p.children (MS3 scans)
plot_spectrum(s); plot_candidates(p)
```

The tables below are the lower-level classes the pipeline itself runs on.

| Object | Where | What it is |
| --- | --- | --- |
| `Spectrum` | `fragments.msnlib` | one MSnLib scan: `smiles`, `precursor_mz`, `ms_level`, `mz`, `intensity`, `metadata` |
| `Bag` | `fragments.candidates` | one measured peak: `mz`, `candidates`, `ms3_spectra` |
| `Candidate` | `fragments.candidates` | one hypothesis for a peak: `formula`, `theoretical_mz`, `atoms`, `mask`, `n_cuts`, `bond_score`, `origins` |
| `FeatureStore` | `intensity.features` | every spectrum's candidates as flat arrays (fields documented on the class) |
| `Workspace` | `intensity.workspace` | examples + features + splits; `.train(config)`, `.evaluate(model, "val")` |
| `TrainConfig`, `Run` | `intensity.train` | one model's settings; a trained model with `.predict(fs, ids)` |
| `PeakMixture` | `ms3.mixing` | an MS2 peak, its candidates and their predicted MS3; `.weights(solver)`, `.fit_cosine(w)` |

```python
from magma_research.intensity import experiments
from magma_research.intensity.metrics import summarize
from magma_research.intensity.workspace import Workspace

data = Workspace.load()                          # cached: a few seconds
run = data.train(experiments.get("gnn"))         # loads results/runs/gnn-<hash>.pt, or trains it
print(summarize(data.evaluate(run, "val")))
```

## Where to change things

| To add or change | Edit |
| --- | --- |
| a candidate feature | a `@feature_block` function in `intensity/features.py` (names and groups follow from it) |
| a model configuration | one entry in `intensity/experiments.py` |
| how candidates combine into a peak, or the loss | `AGGREGATIONS` / `LOSSES` in `intensity/model.py` |
| the network itself | `IntensityModel` in `intensity/model.py` |
| how MS3 weights are solved | `mixing_weights` (and `SOLVERS`) in `ms3/mixing.py` |
| a data or result location | `paths.py` |

Variants are always a named entry in a table or registry, never a new branch at the call site.

## Setup

Python 3.10. The working environment is `.venv` (exact versions: `requirements-lock.txt`).

```sh
uv venv --python 3.10 && uv pip install -e ".[dev]"   # new environment
uv pip install -e . --no-deps                         # existing .venv: only register the package
.venv/bin/python -m pytest -q
```

## Common commands

```sh
python -m magma_research.intensity.experiments all            # train every registered config
python -m magma_research.intensity.experiments gnn --threads 4
python -m magma_research.ms3.bond_score --molecules 100       # bond score vs MS3 score
python -m magma_research.ms3.attribution --limit 50           # batch MS3 attribution
python scripts/run_notebook.py notebooks/02_ms3_mixing.ipynb  # execute a notebook in place
```

```python
from magma_research.fragments.candidates import get_candidate_bags
from magma_research.intensity.inference import load_predictor, predict_spectrum

predictor = load_predictor()   # results/final_model, written by notebook 01
bags = get_candidate_bags(spectrum, spectra=[], peak_assignment="nearest", include_ms3=False)
intensities = predict_spectrum(predictor, spectrum, bags)   # per spectrum.mz, base peak = 1
```

## Data and caches

| Path | Content | If deleted |
| --- | --- | --- |
| `data/msnlib/` | MSnLib JSON-lines files | must be downloaded again |
| `data/magma_examples/` | one MAGMa example per MS2 spectrum (29.8k) | rebuilt by `build_intensity_dataset` (slow) |
| `data/cache/` | raw join, engine SMILES, features, splits, validation records, per-molecule MS3 results | rebuilt automatically |
| `results/runs/` | trained models, `<config name>-<hash>.pt` | retrained (hours for all) |

Things that silently reuse or invalidate caches:

- A run's hash covers every `TrainConfig` field, the feature cache and the split. Changing a
  config, or adding, renaming or re-defaulting a `TrainConfig` field, retrains.
- The feature cache is keyed by the feature names. Adding, renaming or reordering features
  rebuilds it (about 2 minutes) and retrains every model.
- Per-molecule MS3 results are stored under `METHOD` in `ms3/bond_score.py` and the model file.
  **Change `METHOD` whenever the scoring changes** (`PeakMixture.predict`, `score_peak`,
  `compare_peak`, MAGMa settings), otherwise old results are reused.
- The test set is held out: the MS3 experiments use validation molecules only.

## Documentation

- [docs/intensity_model_report.md](docs/intensity_model_report.md): findings on the intensity model
- [docs/next_steps.md](docs/next_steps.md): what remains to train and evaluate, with commands
- [docs/brainstorm/brainstorm.md](docs/brainstorm/brainstorm.md): open questions with figures
- [docs/msnlib_stats/report.md](docs/msnlib_stats/report.md), [docs/msnlib_fields.md](docs/msnlib_fields.md): the dataset
