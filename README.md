# MAGMA Research

MSnLib spectra and their MAGMa candidate fragments, as plain Python objects.

```python
from magma_research.data import Dataset, plot_spectrum, plot_molecule, plot_candidates

train, val = Dataset("train"), Dataset("val")   # MS2 spectra of each split (about 20 s together)
small = Dataset("val", n_molecules=100)         # a random 100 molecules, the same ones for the same seed

s = val[0]                 # Spectrum: s.ms_level, s.smiles, s.collision_energy, s.mz, s.intensity
p = s.peaks[5]             # Peak: p.mz, p.intensity, p.relative_intensity
p.candidates               # [Candidate]: MAGMa's hypotheses (formula, atoms, n_cuts, bond_score); MS2 only
p.children                 # the MS3 scans that isolated this peak; p.children[0].parent_peak is p
plot_spectrum(s); plot_molecule(s); plot_candidates(p)
```

## The model

```python
from magma_research.featurized_dataset import FeaturizedDataset
from magma_research.model import IntensityModel

train = FeaturizedDataset(Dataset("train"))     # MAGMa + 88 features per spectrum, 8 processes (about 20 min)
train.save("data/featurized/train.pt")          # later: FeaturizedDataset.load("data/featurized/train.pt")
batch = train.batch([0, 1, 2])                  # validation: val.batch(ids, mean=train.mean, std=train.std)
model = IntensityModel(88, kind="gnn", atom_dim=23, bond_dim=6)   # the defaults are the trained gnn's sizes
log_p, scores = model(batch)                    # per peak: log predicted intensity; per candidate: score
```

`model.py` is the earlier intensity model's architecture, unchanged. The trained weights in
`results/runs/` load into it: the `gnn` run gives 0.781 validation cosine on `FeaturizedDataset(Dataset("val"))`,
as before. There is no training loop yet.

## Layout

```
src/magma_research/
    data/                 what you work with
        dataset.py            Dataset: reads MSnLib, keeps one split's molecules, links MS3 scans to MS2 peaks
        spectrum.py           Spectrum: one scan, built from its raw MSnLib record
        peak.py               Peak: one m/z, its candidates and its MS3 scans
        candidate.py          Candidate: one MAGMa hypothesis for a peak
        plot.py               plot_spectrum, plot_molecule, plot_candidates
        split.json            the molecule ids of train / val / test
    features.py           featurize(spectrum): the 88 candidate features and the molecule graph
    featurized_dataset.py FeaturizedDataset, collate -> model.Batch
    model.py              IntensityModel (linear / MLP / GNN scorer), losses
    fragments/            MAGMa and the chemistry it needs (data.Spectrum.candidates() calls it)
        candidates.py         get_candidate_bags(smiles, precursor_mz, mz, adduct)
        chemistry.py          formulas, exact masses, canonical fragment graphs
        magma/                MAGMa engine, vendored from ms-pred (do not edit)
tests/
docs/                     MSnLib statistics report and field reference
data/msnlib/   (ignored)  the MSnLib JSON-lines files
```

`data` uses `fragments`; `fragments` knows nothing about spectra or datasets.

## Things to know

- The split is by molecule: every scan of a molecule (all collision energies, its MS3 scans) is in
  the same part. `split.json` is the split the earlier intensity models were trained on.
- `peak.candidates` runs MAGMa for the whole spectrum the first time (about 0.35 s), then keeps it.
- Only MS2 and MS3 scans are loaded (`LEVELS` in `dataset.py`).
- A full `Dataset("train")` holds about 150k spectra and needs about 5 GB of memory.

## Setup

Python 3.10, environment in `.venv` (exact versions: `requirements-lock.txt`).

```sh
uv venv --python 3.10 && uv pip install -e ".[dev]"   # new environment
.venv/bin/python -m pytest -q
```

The earlier training code, the MS3 mixing experiments and their notebooks were removed to rebuild
from this core; they are in commit 901181d, and a read-only copy is in `legacy/`
(`legacy/src/magma_research/intensity/train.py` + `experiments.py` trained the `gnn` run; it imports
the pre-cull package layout, so it does not run against the current tree).

## GLACIER × MS3 alignment

```sh
PYTHONPATH=external/ms-pred/src .venv/bin/python scripts/glacier_ms3_alignment.py   # about 10 min, 12 processes
```

Needs `glacier` (the MassSpecGym-trained GLACIER checkpoint) in the repo root, ms-pred cloned into
`external/ms-pred`, `pip install pygmtools LinSATNet`, and `data/massspecgym/MassSpecGym.tsv` for the
leakage check (1 of 952 val molecules is in MassSpecGym train; it is dropped).
