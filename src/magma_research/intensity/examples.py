"""Build the cached MAGMa intensity examples: one file per MS2 spectrum.

The three ``Intensity*`` classes are the storage format of those files. Their field
names are frozen by the files that already exist; in memory the project works with
``fragments.candidates.Candidate`` / ``Bag`` and ``features.CandidateRow`` / ``BagRow``.

``build_intensity_dataset`` runs MAGMa on every supported MS2 spectrum and saves
its candidate bags with the measured intensities. ``raw.load_raw_examples`` reads
the files back (by field name, so files written by older versions of these
classes still load).
"""
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from tqdm.auto import tqdm

from ..fragments.candidates import SUPPORTED_ADDUCTS, get_candidate_bags
from ..paths import EXAMPLES_DIR


@dataclass(slots=True)
class IntensityCandidate:
    """One structural hypothesis for a fragment peak."""
    candidate_id: str
    graph: dict                       # the fragment's own heavy-atom graph
    ionic_formula: dict[str, int]
    charge: int
    theoretical_mz: float
    parent_atom_indices: list[int]    # its atoms in the MAGMa engine's numbering of the root


@dataclass(slots=True)
class IntensityBag:
    """One observed m/z and all candidate fragments explaining it."""
    peak_index: int
    peak_mz: float
    intensity: float                  # as measured; normalization happens during training
    candidates: list[IntensityCandidate]


@dataclass(slots=True)
class IntensitySpectrum:
    """One training example: root molecule + all peaks that have a candidate."""
    root_smiles: str
    root_graph: dict                  # in the library SMILES' atom order, NOT the engine's (see graph.py)
    precursor_mz: float
    adduct: str
    collision_energy: float
    bags: list[IntensityBag]


def cache_id(usi):
    """File name of a spectrum's example."""
    return hashlib.sha256(str(usi).encode("utf-8")).hexdigest()[:24]


def _spectrum_cache_id(spectrum):
    usi = spectrum.metadata.get("usi")
    if isinstance(usi, (list, tuple)) and usi:
        return cache_id(usi[0])
    return cache_id(f"{spectrum.smiles}|{spectrum.precursor_mz}|{spectrum.metadata.get('feature_id')}|"
                    f"{spectrum.metadata.get('scan_number')}|{spectrum.metadata.get('collision_energy')}")


def _root_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    atoms = [{"element": a.GetSymbol(), "formal_charge": a.GetFormalCharge(), "aromatic": a.GetIsAromatic(),
              "degree": a.GetDegree(), "total_h": a.GetTotalNumHs(), "hybridization": str(a.GetHybridization()),
              "in_ring": a.IsInRing()} for a in mol.GetAtoms()]
    bonds = [{"i": b.GetBeginAtomIdx(), "j": b.GetEndAtomIdx(), "order": b.GetBondTypeAsDouble(),
              "aromatic": b.GetIsAromatic(), "conjugated": b.GetIsConjugated(), "in_ring": b.IsInRing()}
             for b in mol.GetBonds()]
    return {"atoms": atoms, "bonds": bonds}


def _to_intensity_candidate(candidate):
    if not candidate.origins:
        raise ValueError(f"{candidate.id} has no MAGMa origin")
    return IntensityCandidate(
        candidate_id=candidate.id,
        graph=candidate.graph,
        ionic_formula=dict(candidate.formula),
        charge=int(candidate.charge),
        theoretical_mz=float(candidate.theoretical_mz),
        parent_atom_indices=list(candidate.atoms),
    )


def build_intensity_spectrum(spectrum, bags):
    """The example for one MS2 spectrum, or None if no peak has a candidate."""
    if spectrum.ms_level != 2:
        raise ValueError("IntensitySpectrum requires an MS2 spectrum")
    stored = []
    for bag in bags:
        if not bag.candidates:  # only peaks MAGMa can explain are trained on
            continue
        peak_index = bag.candidates[0].peak_index
        if not np.isclose(spectrum.mz[peak_index], bag.mz, atol=1e-8, rtol=0):
            raise ValueError("Candidate bag does not match spectrum peak")
        stored.append(IntensityBag(
            peak_index=peak_index,
            peak_mz=float(bag.mz),
            intensity=float(spectrum.intensity[peak_index]),
            candidates=[_to_intensity_candidate(candidate) for candidate in bag.candidates],
        ))
    if not stored:
        return None
    return IntensitySpectrum(
        root_smiles=spectrum.smiles,
        root_graph=_root_graph(spectrum.smiles),
        precursor_mz=float(spectrum.precursor_mz),
        adduct=spectrum.metadata["adduct"],
        collision_energy=float(spectrum.metadata["collision_energy"]),
        bags=stored,
    )


def _build_one(spectrum, magma_settings):
    """One MS2 spectrum, inside a worker process. MS3 scans are not looked up."""
    bags = get_candidate_bags(spectrum, include_ms3=False, **magma_settings)
    return build_intensity_spectrum(spectrum, bags)


def build_intensity_dataset(spectra, cache_dir=EXAMPLES_DIR, *, mz_tolerance=0.005, ppm_tolerance=20.0,
                            max_tree_depth=3, max_broken_bonds=6, max_boundary_cuts=6,
                            peak_assignment="nearest", num_workers=4, force_rebuild=False):
    """Run MAGMa on every supported MS2 spectrum in parallel; one file per spectrum.

    Each finished example is written immediately (``examples/``). Spectra without
    any candidate (``empty/``) or that failed (``failed/``) are remembered too, so a
    second call only processes what is new unless ``force_rebuild=True``.
    """
    cache_dir = Path(cache_dir)
    folders = {name: cache_dir / name for name in ("examples", "empty", "failed")}
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)
    paths = lambda cid: {"examples": folders["examples"] / f"{cid}.pt", "empty": folders["empty"] / f"{cid}.txt",
                         "failed": folders["failed"] / f"{cid}.txt"}

    ms2 = [s for s in spectra if s.ms_level == 2]
    supported = [s for s in ms2 if s.metadata.get("adduct") in SUPPORTED_ADDUCTS and s.metadata.get("charge") == 1]
    known = {"examples": 0, "empty": 0, "failed": 0}
    jobs = []
    for spectrum in supported:
        cid = _spectrum_cache_id(spectrum)
        state = None if force_rebuild else next((k for k, p in paths(cid).items() if p.exists()), None)
        if state:
            known[state] += 1
        else:
            jobs.append((cid, spectrum))
    print(f"MS2 spectra: {len(ms2)} | supported: {len(supported)} | cached: {known['examples']} | "
          f"known empty: {known['empty']} | known failed: {known['failed']} | remaining: {len(jobs)}")
    if not jobs:
        return

    settings = dict(mz_tolerance=mz_tolerance, ppm_tolerance=ppm_tolerance, max_tree_depth=max_tree_depth,
                    max_broken_bonds=max_broken_bonds, max_boundary_cuts=max_boundary_cuts,
                    peak_assignment=peak_assignment)
    done = {"built": 0, "empty": 0, "failed": 0}
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_build_one, spectrum, settings): cid for cid, spectrum in jobs}
        progress = tqdm(as_completed(futures), total=len(futures), desc="Generating MAGMa candidates", unit="spectrum")
        for future in progress:
            target = paths(futures[future])
            try:
                example = future.result()
            except Exception as exc:  # recorded per spectrum so one bad molecule cannot stop the build
                message = f"{type(exc).__name__}: {exc}"
                target["failed"].write_text(message)
                done["failed"] += 1
                tqdm.write(f"FAILED {futures[future]}: {message}")
            else:
                if example is None:
                    target["empty"].touch()
                    done["empty"] += 1
                else:
                    torch.save(example, target["examples"])
                    done["built"] += 1
            progress.set_postfix(done)
    print(f"Finished: {done}")
