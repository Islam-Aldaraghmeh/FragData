"""The MS2/MS3 records the MS3 experiments run on: a trained model's validation molecules."""
from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..fragments.msnlib import Spectrum
from ..intensity.workspace import Workspace
from ..paths import CACHE_DIR, MSNLIB_PATH

RECORDS_VERSION = 1


def collect_features(fs, examples, spec_ids, msnlib_path=MSNLIB_PATH):
    """[(molecule id, MSnLib MS2/MS3 records, {target MS2 USIs})], one entry per feature and molecule.

    Only records annotated with that molecule's own structure are kept, so a scan that
    MSnLib annotates with two compounds never brings in the other compound's records.
    """
    usi_of = {e["cache_id"]: e["usi"] for e in examples}
    meta = fs.meta.iloc[np.asarray(spec_ids)]
    wanted = {}  # feature -> molecule -> (target USIs, that molecule's SMILES)
    for cache_id, feature_id, mol_id, smiles in zip(meta["cache_id"], meta["feature_id"], meta["mol_id"], meta["smiles"]):
        usis, structures = wanted.setdefault(feature_id, {}).setdefault(mol_id, (set(), set()))
        usis.add(usi_of[cache_id])
        structures.add(smiles)
    records = {}
    with Path(msnlib_path).open(encoding="utf-8") as handle:
        for line in handle:
            if '"SINGLE_BEST_SCAN"' not in line:
                continue
            r = json.loads(line)
            if r.get("feature_id") in wanted and int(r["ms_level"]) in (2, 3):
                records.setdefault(r["feature_id"], []).append(r)
    features = []
    for feature_id, by_molecule in wanted.items():
        for mol_id, (usis, structures) in by_molecule.items():
            own = [r for r in records.get(feature_id, []) if r["smiles"] in structures]
            if own:
                features.append((mol_id, own, usis))
    return features


def target_scans(records, targets):
    """[(target MS2 spectrum, the spectra to search for its MS3 scans)] for one feature's records."""
    related = [Spectrum.from_record(dict(r)) for r in records]
    return [(ms2, [s for s in related if s.smiles == ms2.smiles]) for ms2 in related
            if ms2.ms_level == 2 and ms2.metadata["usi"][0] in targets]


@dataclass
class ValidationRecords:
    """MS2/MS3 records of the validation molecules of one trained model."""
    model: str                 # the run file the split belongs to (its name encodes data and split)
    molecules: list            # every validation molecule id, sorted (also those without MS3 data)
    entries: list              # [(molecule id, records, target MS2 USIs)], one per feature

    @property
    def features(self):
        """[(records, target MS2 USIs)], one per feature."""
        return [(records, usis) for _, records, usis in self.entries]

    @property
    def by_molecule(self):
        """{molecule id: [(records, target MS2 USIs)]} for the molecules that have records."""
        grouped = {}
        for mol_id, records, usis in self.entries:
            grouped.setdefault(mol_id, []).append((records, usis))
        return grouped


def load_validation_records(run, data=None, force=False, cache_dir=CACHE_DIR, msnlib_path=MSNLIB_PATH):
    """Validation molecules of ``run`` with their MS2/MS3 records; the test set stays held out.

    Building it loads the dataset and scans MSnLib (about 15 s); the result is stored
    next to the other caches and reloaded in about a second. The stored copy is used only
    if it belongs to this model and this MSnLib file; otherwise it is rebuilt.
    """
    msnlib_path = Path(msnlib_path)
    path = Path(cache_dir) / f"ms3_validation_records_{run.path.stem}.pkl"
    source = [msnlib_path.name, msnlib_path.stat().st_size] if msnlib_path.exists() else None
    if path.exists() and not force:
        with path.open("rb") as handle:
            saved = pickle.load(handle)
        if (saved.get("version") == RECORDS_VERSION and saved.get("model") == run.path.stem
                and (source is None or saved.get("msnlib") == source)):
            return ValidationRecords(saved["model"], saved["molecules"], saved["entries"])
    if source is None:
        raise FileNotFoundError(f"{msnlib_path} is needed to build the validation records")
    data = data or Workspace.load(verbose=False)
    key = run.cfg.key(data.data_key())  # run files are named <name>-<hash of settings, data and split>.pt
    if not run.path.stem.endswith(f"-{key}"):
        raise ValueError(f"{run.path.name} was not trained on the current data and split (their run hash is {key})")
    val = data.ids("val")
    saved = {"version": RECORDS_VERSION, "model": run.path.stem, "msnlib": source,
             "molecules": sorted(set(data.fs.meta["mol_id"].values[val])),
             "entries": collect_features(data.fs, data.examples, val, msnlib_path)}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        pickle.dump(saved, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temporary, path)
    return ValidationRecords(saved["model"], saved["molecules"], saved["entries"])
