"""Spectrum / Peak / Candidate from hand-made records, and the MS2 -> MS3 linking; needs no data files."""
import numpy as np
import pytest

from magma_research.data import Spectrum
from magma_research.data.candidate import formula_text
from magma_research.data.dataset import Dataset
from magma_research.fragments.magma import FragmentEngine, ion2mass

SMILES = "CC(C)NCC(O)COc1cccc2ccccc12"  # propranolol
FEATURE = "file.mzML msn trees:1"


def record(ms_level, scan, peaks, **extra):
    return {"ms_level": ms_level, "smiles": SMILES, "inchikey": "BKIMMITUMNQMOS-UHFFFAOYSA-N",
            "compound_name": "propranolol", "usi": [f"scan:{scan}"], "collision_energy": 30.0,
            "precursor_mz": 260.1645, "adduct": "[M+H]+", "charge": 1, "merge_type": "SINGLE_BEST_SCAN",
            "feature_id": FEATURE, "scan_number": scan, "peaks": peaks, **extra}


@pytest.fixture(scope="module")
def scans():
    """An MS2 scan of fragment masses plus the intact ion, and one MS3 scan of its 116 m/z peak."""
    engine = FragmentEngine(SMILES, max_tree_depth=3, max_broken_bonds=6)
    engine.generate_fragments()
    masses = np.unique(np.round(np.asarray(engine.get_frag_masses()[3], float) + ion2mass["[M+H]+"], 4))
    mz = list(masses[::max(1, len(masses) // 6)][:6]) + [engine.full_weight + ion2mass["[M+H]+"]]
    ms2 = record(2, 1, [[m, 10.0 * (k + 1)] for k, m in enumerate(mz)])
    ms3 = record(3, 2, [[50.0, 5.0], [70.0, 1.0]], msn_precursor_mzs=[260.1645, mz[3]],
                 msn_collision_energies=[30.0, 45.0], collision_energy=45.0)
    return ms2, ms3


def test_spectrum_peaks_and_candidates(scans):
    s = Spectrum(scans[0])
    assert s.ms_level == 2 and len(s) == len(s.mz) == len(s.peaks) and s.molecule_id == "BKIMMITUMNQMOS"
    assert s.peaks[-1].relative_intensity == 1 and s.peak_at(s.mz[2] + 0.001) is s.peaks[2] and s.peak_at(1.0) is None
    intact = s.peaks[-1].candidates
    assert intact and all(c.peak is s.peaks[-1] for c in intact)
    whole = max(intact, key=lambda c: len(c.atoms))
    assert len(whole.atoms) == s.molecule.GetNumAtoms() and whole.n_cuts == 0 and abs(whole.mass_error_ppm) < 20
    assert all(c.atoms == c.all_atoms[0] for p in s.peaks for c in p.candidates)


def test_ms3_has_no_candidates_and_the_isolated_mz(scans):
    s = Spectrum(scans[1])
    assert s.precursor_mz == scans[1]["msn_precursor_mzs"][-1]
    with pytest.raises(ValueError):
        s.candidates()


def test_link_connects_ms3_to_the_ms2_peak_it_isolated(scans):
    ms2, ms3 = Spectrum(scans[0]), Spectrum(scans[1])
    Dataset._link([ms2, ms3])
    assert ms3.parent_peak is ms2.peaks[3] and ms2.peaks[3].children == [ms3] and ms2.children == [ms3]


def test_formula_text():
    assert formula_text({"C": 7, "H": 7, "O": 1}) == "C7H7O"
    assert formula_text({"C": 1, "O": 2}) == "CO2" and formula_text({"H": 2, "O": 1}) == "H2O"
