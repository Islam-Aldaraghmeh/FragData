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

The intensity model, the MS3 mixing experiments and their notebooks were removed to rebuild from
this core; they are in commit 901181d.
