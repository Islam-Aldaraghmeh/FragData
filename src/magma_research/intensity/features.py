"""Flat, cached feature arrays for candidate-level intensity models.

Layout (all spectra concatenated, contiguous per spectrum):

    spectrum  -> bags        spec_bag_ptr[s] : spec_bag_ptr[s+1]
    bag       -> candidates  bag_cand_ptr[b] : bag_cand_ptr[b+1]
    spectrum  -> root atoms  spec_atom_ptr[s] : spec_atom_ptr[s+1]
    candidate -> its atoms   cand_atom_ptr[c] : cand_atom_ptr[c+1]  (global atom ids)
    candidate -> cut bonds   cand_cut_ptr[c]  : cand_cut_ptr[c+1]   (inside/outside atom ids)

Every candidate feature is derived from the MAGMa-aligned root graph
(``graph.mol_graph`` of the engine SMILES), the candidate's ionic formula and
the observed peak. No feature reads a measured intensity.

The candidate features are built from registered blocks (``@feature_block``): one
small function per group of columns. Names, groups and column order all follow
from the order the blocks are defined in.
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import pandas as pd

from ..paths import CACHE_DIR
from .graph import ELEMENTS, HYBRIDIZATIONS, engine_smiles, engine_smiles_map, mol_graph, verify_alignment

FEATURE_VERSION = "feat-v1"
FORMULA_ELEMENTS = ("C", "H", "N", "O", "S", "F", "Cl", "Br")
HALOGENS = ("F", "Cl", "Br", "I")

# Named neutral losses (precursor ion formula minus fragment ion formula).
NAMED_LOSSES = {
    "H2O": {"H": 2, "O": 1}, "NH3": {"N": 1, "H": 3}, "CO": {"C": 1, "O": 1},
    "CO2": {"C": 1, "O": 2}, "H2O+CO": {"C": 1, "H": 2, "O": 2}, "CH3OH": {"C": 1, "H": 4, "O": 1},
    "CH2O": {"C": 1, "H": 2, "O": 1}, "HCN": {"C": 1, "H": 1, "N": 1},
    "HNCO": {"C": 1, "H": 1, "N": 1, "O": 1}, "CH5N": {"C": 1, "H": 5, "N": 1},
    "C2H2O": {"C": 2, "H": 2, "O": 1}, "C2H4": {"C": 2, "H": 4}, "HF": {"H": 1, "F": 1},
    "HCl": {"H": 1, "Cl": 1}, "H2S": {"H": 2, "S": 1}, "SO2": {"S": 1, "O": 2},
}
DH_BINS = tuple(range(-3, 5))  # H on ion minus H on its atoms; +1 = plain protonated cleavage
CUT_PAIRS = ("C-C", "C-N", "C-O", "C-S", "C-X", "N-S", "O-S", "other")  # broken-bond categories
ATOM_COUNTS = ("aromatic", "in_ring", "basic_n", "arom_n", "amide_n", "formal_charge", "carbonyl", "total_h")

ATOM_FEATURE_NAMES = (
    *[f"el={e}" for e in ("other", *ELEMENTS)], *[f"hyb={h}" for h in ("other", *HYBRIDIZATIONS)],
    "total_h", "degree", "formal_charge", "aromatic", "in_ring", "carbonyl", "basic_n",
    "arom_n", "amide_n",
)
BOND_FEATURE_NAMES = ("single", "double", "triple", "aromatic", "conjugated", "in_ring")


# ---------------------------------------------------------------------------
# Input: what the features need to know about one spectrum's candidates
# ---------------------------------------------------------------------------

class CandidateRow(NamedTuple):
    formula: dict              # elemental counts of the ion
    charge: int
    theoretical_mz: float
    atoms: np.ndarray          # its atoms as indices into the root graph


class BagRow(NamedTuple):
    peak_index: int
    mz: float
    intensity: float           # measured: the training target, never a feature
    candidates: list           # [CandidateRow]


def _atom_matrix(g):
    a = g["atom"]
    el = np.eye(len(ELEMENTS) + 1, dtype=np.float32)[a["element_id"]]
    hy = np.eye(len(HYBRIDIZATIONS) + 1, dtype=np.float32)[a["hyb_id"]]
    rest = np.stack([a["total_h"] / 3.0, a["degree"] / 4.0, a["formal_charge"], a["aromatic"],
                     a["in_ring"], a["carbonyl"], a["basic_n"], a["arom_n"], a["amide_n"]],
                    axis=1).astype(np.float32)
    return np.concatenate([el, hy, rest], axis=1)


def _bond_matrix(g):
    b = g["bond"]
    order = b["order"]
    return np.stack([(order == 1) & ~b["aromatic"], order == 2, order == 3, b["aromatic"],
                     b["conjugated"], b["in_ring"]], axis=1).astype(np.float32)


def _formula_vector(formula, elements=FORMULA_ELEMENTS):
    return np.array([formula.get(e, 0) for e in elements], dtype=np.float32)


def _count_matmul(a, b):
    """Integer counts via matmul. numpy's Accelerate backend can emit spurious
    floating-point warnings here, so compute in float64 and verify exactness."""
    with np.errstate(all="ignore"):
        out = a @ b.astype(np.float64)
    rounded = np.rint(out)
    if not np.allclose(out, rounded):
        raise AssertionError("count matmul produced non-integer values")
    return rounded


def _context(ex, graph):
    """One spectrum's candidates as arrays: everything the feature blocks share."""
    n, el, atom, bond = graph["n_atoms"], graph["element"], graph["atom"], graph["bond"]
    bags = [BagRow(*bag) for bag in ex["bags"]]             # cached examples store plain tuples in this order
    cands = [CandidateRow(*c) for bag in bags for c in bag.candidates]
    cand_bag = np.repeat(np.arange(len(bags)), [len(bag.candidates) for bag in bags]).astype(np.int64)
    atoms = [c.atoms.astype(np.int64) for c in cands]
    lengths = np.array([len(a) for a in atoms], np.int64)
    flat_atoms = np.concatenate(atoms)
    member = np.zeros((len(cands), n), bool)                # candidate x root atom
    member[np.repeat(np.arange(len(cands)), lengths), flat_atoms] = True
    inside_i, inside_j = member[:, bond["i"]], member[:, bond["j"]]
    cut = inside_i ^ inside_j                               # candidate x bond: exactly one end inside the fragment

    precursor = {e: int((el == e).sum()) for e in set(el)}  # ion formula of the molecule the candidates come from
    precursor["H"] = int(atom["total_h"].sum()) + int(ex["adduct"] == "[M+H]+")
    if "precursor_formula" in ex:                           # a fragment used as the input molecule
        precursor = dict(ex["precursor_formula"])
    ion = np.stack([_formula_vector(c.formula) for c in cands])

    atom_cols = np.stack([atom[name] for name in ATOM_COUNTS], axis=1)
    frag_counts = _count_matmul(member.astype(np.float64), atom_cols)
    return SimpleNamespace(
        example=ex, graph=graph, bags=bags, n_atoms=n, n_cands=len(cands), cand_bag=cand_bag,
        lengths=lengths, heavy=lengths.astype(np.float32), flat_atoms=flat_atoms,
        inside_i=inside_i, cut=cut, n_cut=cut.astype(np.float64).sum(1),
        ion=ion, loss=_formula_vector(precursor)[None, :] - ion,           # per FORMULA_ELEMENTS
        frag=dict(zip(ATOM_COUNTS, frag_counts.T)),                         # per-candidate sums over its atoms
        root=dict(zip(ATOM_COUNTS, atom_cols.sum(0))),                      # the same sums over the whole root
        theoretical_mz=np.array([c.theoretical_mz for c in cands], np.float64),
        peak_mz=np.array([bags[b].mz for b in cand_bag], np.float64),
        precursor_mz=ex["precursor_mz"], collision_energy=ex["collision_energy"],
    )


# ---------------------------------------------------------------------------
# Candidate features: one registered function per block of columns
# ---------------------------------------------------------------------------

FEATURE_BLOCKS = []  # [(group, names, function)] in column order


def feature_block(group, names):
    """Register ``function(context) -> array [candidates, len(names)]`` as the next feature columns.

    ``group`` is the name the block is ablated and permuted under. To add features,
    write a new block (or add a column and its name to one). Any change to the names
    changes the feature cache key and every trained run's hash; trained runs also
    depend on the column order.
    """
    def register(function):
        FEATURE_BLOCKS.append((group, tuple(names), function))
        return function
    return register


@feature_block("mass/formula", ["frag_mz_frac", "neutral_loss_mass", "log_neutral_loss_mass",
                                "frag_heavy_frac", "frag_heavy", "is_intact"])
def _mass(c):
    loss_mass = np.clip(c.precursor_mz - c.theoretical_mz, 0, None)
    return np.stack([c.theoretical_mz / c.precursor_mz, loss_mass / 100.0, np.log1p(loss_mass) / 5.0,
                     c.heavy / c.n_atoms, c.heavy / 30.0, (c.lengths == c.n_atoms).astype(np.float32)], axis=1)


@feature_block("h_shift", ["dH", *[f"dH={d}" for d in DH_BINS]])
def _h_shift(c):
    dH = c.ion[:, FORMULA_ELEMENTS.index("H")] - c.frag["total_h"]
    onehot = (np.clip(dH, DH_BINS[0], DH_BINS[-1])[:, None] == np.array(DH_BINS)[None, :]).astype(np.float32)
    return np.column_stack([dH, onehot])


@feature_block("mass/formula", ["rdbe_ion", "odd_electron", *[f"frag_{e}" for e in FORMULA_ELEMENTS],
                                *[f"loss_{e}" for e in FORMULA_ELEMENTS]])
def _ion_formula(c):
    count = lambda element: c.ion[:, FORMULA_ELEMENTS.index(element)]
    rdbe = count("C") - (count("H") + count("F") + count("Cl") + count("Br")) / 2 + count("N") / 2 + 1
    odd = (np.round(2 * rdbe) % 2 == 0).astype(np.float32)
    return np.column_stack([rdbe / 10.0, odd, c.ion / 10.0, c.loss / 10.0])


@feature_block("named_losses", [f"loss={name}" for name in NAMED_LOSSES])
def _named_losses(c):
    return np.stack([np.all(c.loss == _formula_vector(formula)[None, :], axis=1)
                     for formula in NAMED_LOSSES.values()], axis=1).astype(np.float32)


@feature_block("mass_error", ["mass_error_ppm", "abs_mass_error_ppm"])
def _mass_error(c):
    ppm = (c.peak_mz - c.theoretical_mz) / c.theoretical_mz * 1e6
    return np.stack([ppm / 10.0, np.abs(ppm) / 10.0], axis=1)


@feature_block("bond_cuts", ["n_cut", "n_cut_ring", "n_cut_aromatic", "n_cut_multiple",
                             *[f"cut_{pair}" for pair in CUT_PAIRS], "cut_amide_CN", "cut_ester_CO",
                             "cut_carbonyl_adjacent", "cut_benzylic", "cut_conjugated"])
def _bond_cuts(c):
    """How many broken bonds of each kind (a bond is broken when one end is outside the fragment)."""
    el, atom, bond = c.graph["element"], c.graph["atom"], c.graph["bond"]
    bi, bj = bond["i"], bond["j"]
    if not len(bi):
        return np.zeros((c.n_cands, 17))
    ei, ej = el[bi], el[bj]
    pair = np.array(["-".join(sorted((x, y))) for x, y in zip(ei, ej)])
    halogen = np.isin(ei, HALOGENS) | np.isin(ej, HALOGENS)
    kinds = {"C-C": pair == "C-C", "C-N": pair == "C-N", "C-O": pair == "C-O", "C-S": pair == "C-S",
             "C-X": halogen & ((ei == "C") | (ej == "C")), "N-S": pair == "N-S", "O-S": pair == "O-S"}
    kinds["other"] = ~np.any(np.stack(list(kinds.values())), axis=0)
    carbonyl, aromatic = atom["carbonyl"], atom["aromatic"]
    single = (bond["order"] == 1) & ~bond["aromatic"]
    columns = [bond["in_ring"], bond["aromatic"], bond["order"] >= 2, *[kinds[pair] for pair in CUT_PAIRS],
               single & ((carbonyl[bi] & (ej == "N")) | (carbonyl[bj] & (ei == "N"))),   # amide C-N
               single & ((carbonyl[bi] & (ej == "O")) | (carbonyl[bj] & (ei == "O"))),   # ester C-O
               single & (carbonyl[bi] | carbonyl[bj]),                                   # next to a carbonyl
               ~bond["aromatic"] & (aromatic[bi] ^ aromatic[bj]),                        # benzylic
               bond["conjugated"]]
    return np.column_stack([c.n_cut, _count_matmul(c.cut.astype(np.float64), np.stack(columns, axis=1))])


@feature_block("fragment_chemistry", ["frag_aromatic_atoms", "frag_ring_atoms", "frag_aromatic_frac",
                                      "frag_basic_N", "frag_aromatic_N", "frag_amide_N", "loss_basic_N",
                                      "loss_aromatic_N", "frag_charge", "frag_carbonyl"])
def _fragment_chemistry(c):
    frag, root = c.frag, c.root
    return np.stack([frag["aromatic"] / 10.0, frag["in_ring"] / 10.0, frag["aromatic"] / c.heavy,
                     frag["basic_n"], frag["arom_n"], frag["amide_n"],
                     root["basic_n"] - frag["basic_n"], root["arom_n"] - frag["arom_n"],
                     frag["formal_charge"], frag["carbonyl"]], axis=1)


@feature_block("bag_context", ["bag_log_n_cand", "bag_is_min_cut", "bag_cut_minus_min"])
def _bag_context(c):
    """How a candidate compares with the other candidates of its peak."""
    bag_size = np.bincount(c.cand_bag, minlength=len(c.bags))
    fewest_cuts = np.full(len(c.bags), np.inf)
    np.minimum.at(fewest_cuts, c.cand_bag, c.n_cut)
    extra_cuts = c.n_cut - fewest_cuts[c.cand_bag]
    return np.stack([np.log1p(bag_size[c.cand_bag]), (extra_cuts == 0).astype(np.float32), extra_cuts], axis=1)


@feature_block("conditions", ["ce", "ce_sq", "precursor_mz", "root_heavy", "adduct_MH", "root_basic_N",
                              "root_aromatic_N"])
def _conditions(c):
    """The same for every candidate of the spectrum: collision energy and the molecule."""
    ce = (c.collision_energy - 35.0) / 20.0
    row = np.array([ce, ce ** 2, c.precursor_mz / 500.0, float(c.n_atoms) / 30.0,
                    float(c.example["adduct"] == "[M+H]+"), c.root["basic_n"], c.root["arom_n"]], np.float32)
    return np.broadcast_to(row, (c.n_cands, len(row)))


def candidate_feature_names():
    return [name for _, names, _ in FEATURE_BLOCKS for name in names]


FEATURE_GROUPS = {}  # {group: its feature names}
for _group, _names, _ in FEATURE_BLOCKS:
    FEATURE_GROUPS[_group] = FEATURE_GROUPS.get(_group, ()) + _names
# Roughly the candidate information the first experiment gave its model.
ORIGINAL_FEATURES = ("frag_mz_frac", "mass_error_ppm", "frag_heavy_frac", "frag_C", "frag_H", "frag_N",
                     "frag_O", "frag_S", "frag_F", "frag_Cl", "frag_Br", "ce", "precursor_mz", "adduct_MH")


def group_columns(names, group):
    """Column indices of a feature group within ``names``."""
    return [i for i, name in enumerate(names) if name in FEATURE_GROUPS[group]]


def _featurize_one(args):
    """All arrays of one spectrum (runs in a worker process)."""
    ex, root_smiles = args
    # ex["graph"] replaces the SMILES-derived root graph (e.g. a fragment used as the input molecule).
    g = ex.get("graph") or mol_graph(root_smiles)
    g_orig = g if "graph" in ex else mol_graph(ex["smiles"])
    c = _context(ex, g)
    blocks = [function(c) for _, _, function in FEATURE_BLOCKS]
    for (_, names, function), block in zip(FEATURE_BLOCKS, blocks):
        if block.shape != (c.n_cands, len(names)):
            raise AssertionError(f"feature block {function.__name__} returned {block.shape[1:]} columns for {len(names)} names")

    # Broken-bond endpoints for graph models: the atom inside and the atom outside the fragment.
    bi, bj = g["bond"]["i"], g["bond"]["j"]
    cut_row, cut_bond = np.nonzero(c.cut)
    inside_is_i = c.inside_i[cut_row, cut_bond]
    return {
        "cand_feat": np.concatenate(blocks, axis=1).astype(np.float32), "cand_bag": c.cand_bag,
        "cand_atoms": c.flat_atoms.astype(np.int32), "cand_atom_len": c.lengths, "cut_row": cut_row.astype(np.int64),
        "cut_in": np.where(inside_is_i, bi[cut_bond], bj[cut_bond]).astype(np.int32),
        "cut_out": np.where(inside_is_i, bj[cut_bond], bi[cut_bond]).astype(np.int32),
        "atom_feat": _atom_matrix(g), "edge": np.stack([bi, bj]).astype(np.int32),
        "bond_feat": _bond_matrix(g),
        "atom_feat_orig": _atom_matrix(g_orig), "edge_orig": np.stack([g_orig["bond"]["i"], g_orig["bond"]["j"]]).astype(np.int32),
        "bond_feat_orig": _bond_matrix(g_orig),
        "bag_mz": np.array([bag.mz for bag in c.bags], np.float64),
        "bag_int": np.array([bag.intensity for bag in c.bags], np.float64),
        "bag_peak_index": np.array([bag.peak_index for bag in c.bags], np.int32),
    }


@dataclass
class FeatureStore:
    """Every spectrum's arrays concatenated (see the module docstring), plus per-spectrum metadata."""
    spec_bag_ptr: np.ndarray       # spectrum -> its bags
    spec_cand_ptr: np.ndarray      # spectrum -> its candidates
    spec_atom_ptr: np.ndarray      # spectrum -> its root atoms
    spec_edge_ptr: np.ndarray      # spectrum -> its root bonds
    bag_cand_ptr: np.ndarray       # bag -> its candidates
    bag_spec: np.ndarray           # bag -> its spectrum
    bag_mz: np.ndarray
    bag_int: np.ndarray            # measured intensity (the target)
    bag_peak_index: np.ndarray     # the bag's peak in the full measured spectrum
    cand_feat: np.ndarray          # [candidates, features], columns = cand_feature_names
    cand_bag: np.ndarray           # candidate -> its bag
    cand_atom_ptr: np.ndarray      # candidate -> its entries in cand_atoms
    cand_atoms: np.ndarray         # global root-atom ids
    cand_cut_ptr: np.ndarray       # candidate -> its entries in cut_in / cut_out
    cut_in: np.ndarray             # per broken bond: the atom inside the fragment
    cut_out: np.ndarray            # ... and the atom outside
    atom_feat: np.ndarray          # root graph in MAGMa's atom order
    edge: np.ndarray
    bond_feat: np.ndarray
    atom_feat_orig: np.ndarray     # root graph in the library SMILES' atom order (the old bug, for ablations)
    edge_orig: np.ndarray
    bond_feat_orig: np.ndarray
    meta: pd.DataFrame             # one row per spectrum
    key: str = ""                  # identifies the cached features

    @property
    def cand_feature_names(self):
        return candidate_feature_names()

    @property
    def n_spectra(self):
        return len(self.spec_bag_ptr) - 1

    def summary(self):
        return {
            "spectra": self.n_spectra, "molecules": int(self.meta["mol_id"].nunique()),
            "bags": int(len(self.bag_int)), "candidates": int(len(self.cand_bag)),
            "candidate_features": int(self.cand_feat.shape[1]), "root_atoms": int(len(self.atom_feat)),
        }


def ranges(ptr, ids):
    """Flat positions ptr[i]:ptr[i+1] for every i in ``ids`` (in order), and each range's length."""
    starts, lengths = ptr[ids], ptr[ids + 1] - ptr[ids]
    return np.repeat(starts - np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths) + np.arange(lengths.sum()), lengths


def _concat(parts, key):
    return np.concatenate([p[key] for p in parts], axis=0)


def _ptr(lengths):
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)


def _assemble(parts, examples, engine):
    """Concatenate per-spectrum feature parts into global CSR-style arrays."""
    n_bags = np.array([len(p["bag_mz"]) for p in parts])
    n_cands = np.array([len(p["cand_bag"]) for p in parts])
    n_atoms = np.array([len(p["atom_feat"]) for p in parts])
    bag_off, cand_off, atom_off = _ptr(n_bags), _ptr(n_cands), _ptr(n_atoms)

    cand_bag = np.concatenate([p["cand_bag"] + bag_off[i] for i, p in enumerate(parts)])
    cand_atoms = np.concatenate([p["cand_atoms"] + atom_off[i] for i, p in enumerate(parts)]).astype(np.int32)
    cut_row = np.concatenate([p["cut_row"] + cand_off[i] for i, p in enumerate(parts)])
    cut_in = np.concatenate([p["cut_in"] + atom_off[i] for i, p in enumerate(parts)]).astype(np.int32)
    cut_out = np.concatenate([p["cut_out"] + atom_off[i] for i, p in enumerate(parts)]).astype(np.int32)
    edge = np.concatenate([p["edge"] + atom_off[i] for i, p in enumerate(parts)], axis=1)
    edge_orig = np.concatenate([p["edge_orig"] + atom_off[i] for i, p in enumerate(parts)], axis=1)
    n_edges = np.array([p["edge"].shape[1] for p in parts])

    arrays = {
        "spec_bag_ptr": bag_off, "spec_cand_ptr": cand_off, "spec_atom_ptr": atom_off,
        "spec_edge_ptr": _ptr(n_edges),
        "bag_cand_ptr": _ptr(np.bincount(cand_bag, minlength=int(bag_off[-1]))),
        "bag_spec": np.repeat(np.arange(len(parts)), n_bags),
        "bag_mz": _concat(parts, "bag_mz"), "bag_int": _concat(parts, "bag_int"),
        "bag_peak_index": _concat(parts, "bag_peak_index"),
        "cand_feat": _concat(parts, "cand_feat"), "cand_bag": cand_bag,
        "cand_atom_ptr": _ptr(np.concatenate([p["cand_atom_len"] for p in parts])),
        "cand_atoms": cand_atoms,
        "cand_cut_ptr": _ptr(np.bincount(cut_row, minlength=int(cand_off[-1]))),
        "cut_in": cut_in, "cut_out": cut_out,
        "atom_feat": _concat(parts, "atom_feat"), "edge": edge, "bond_feat": _concat(parts, "bond_feat"),
        "atom_feat_orig": _concat(parts, "atom_feat_orig"), "edge_orig": edge_orig,
        "bond_feat_orig": _concat(parts, "bond_feat_orig"),
    }
    if not np.all(np.diff(cut_row) >= 0):
        raise AssertionError("cut rows must be sorted by candidate")

    # Spectrum-level metadata, including the full measured spectrum's norms.
    rows = []
    for e, n in zip(examples, n_atoms):
        I = e["peaks"][:, 1].astype(np.float64)
        rows.append({
            "cache_id": e["cache_id"], "mol_id": e["inchikey"][:14], "inchikey": e["inchikey"],
            "smiles": e["smiles"], "engine_smiles": engine[e["smiles"]],
            "compound_name": e["compound_name"], "feature_id": e["feature_id"],
            "collision_energy": e["collision_energy"], "precursor_mz": e["precursor_mz"],
            "adduct": e["adduct"], "n_atoms": n, "n_peaks_full": len(I),
            "full_int_sum": I.sum(), "full_int_l2": np.linalg.norm(I),
            "precursor_purity": e["precursor_purity"], "quality_chimeric": e["quality_chimeric"],
            "usi_n_structures": e["usi_n_structures"],
            "engine_reordered": e["smiles"] != engine[e["smiles"]],
        })
    meta = pd.DataFrame(rows)
    meta["n_bags"] = n_bags
    meta["n_cands"] = n_cands

    return arrays, meta


def build_feature_store(examples, cache_dir=CACHE_DIR, num_workers=8, force=False, verbose=True):
    key = hashlib.sha256(json.dumps({
        "version": FEATURE_VERSION, "names": candidate_feature_names(),
        "ids": [e["cache_id"] for e in examples],
    }).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"features_{key}.npz"
    meta_path = Path(cache_dir) / f"features_{key}_meta.pkl"
    if path.exists() and meta_path.exists() and not force:
        start = time.time()
        with np.load(path) as data:
            arrays = {k: data[k] for k in data.files}
        meta = pd.read_pickle(meta_path)
        if verbose:
            print(f"Loaded cached features in {time.time() - start:.1f}s ({path.name})")
        return FeatureStore(**arrays, meta=meta, key=key)

    start = time.time()
    engine = engine_smiles_map([e["smiles"] for e in examples], num_workers=num_workers)
    jobs = [(e, engine[e["smiles"]]) for e in examples]
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        parts = list(pool.map(_featurize_one, jobs, chunksize=32))
    if verbose:
        print(f"Featurized {len(parts):,} spectra in {time.time() - start:.1f}s")

    arrays, meta = _assemble(parts, examples, engine)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    meta.to_pickle(meta_path)
    if verbose:
        print(f"Saved features to {path.name} ({path.stat().st_size / 1e9:.2f} GB)")
    return FeatureStore(**arrays, meta=meta, key=key)


_NO_METADATA = {"cache_id": "inference", "smiles": "", "inchikey": "", "compound_name": None, "feature_id": None,
                "peaks": np.zeros((1, 2), np.float32), "precursor_purity": np.nan, "quality_chimeric": None,
                "usi_n_structures": 1}


def feature_store(examples, engine=None):
    """FeatureStore built on the fly (nothing cached) for examples that may lack MSnLib metadata.

    An example needs ``adduct``, ``collision_energy``, ``precursor_mz`` and ``bags``, plus
    either ``smiles`` (``engine`` then maps it to MAGMa's SMILES) or its own root ``graph``
    and ``precursor_formula`` (a fragment used as the input molecule).
    """
    engine = engine or {"": ""}
    examples = [{**_NO_METADATA, **ex} for ex in examples]
    parts = [_featurize_one((ex, engine.get(ex["smiles"]))) for ex in examples]
    arrays, meta = _assemble(parts, examples, engine)
    return FeatureStore(**arrays, meta=meta, key="inference")


def featurize_candidate_bags(spectrum, bags, collision_energy=None):
    """FeatureStore for one spectrum straight from ``get_candidate_bags`` output.

    Use this at inference time: ``spectrum`` is a ``Spectrum`` (MS2, with
    ``metadata['adduct']``), ``bags`` the list returned by
    ``get_candidate_bags(..., peak_assignment='nearest')``.
    Measured intensities are only copied for plotting/evaluation; features never
    read them. Empty bags are skipped (they cannot receive intensity).
    """
    ce = float(spectrum.metadata["collision_energy"] if collision_energy is None else collision_energy)
    rows = []
    for bag in bags:
        if not bag.candidates:
            continue
        peak_index = bag.candidates[0].peak_index
        rows.append(BagRow(peak_index, float(bag.mz), float(spectrum.intensity[peak_index]), [
            CandidateRow(dict(c.formula), int(c.charge), float(c.theoretical_mz), np.asarray(c.atoms, dtype=np.int16))
            for c in bag.candidates]))
    if not rows:
        raise ValueError("No bag has a MAGMa candidate")
    engine = engine_smiles(spectrum.smiles)
    if verify_alignment(mol_graph(engine), [(c.formula, c.atoms) for row in rows for c in row.candidates]):
        raise AssertionError("MAGMa atom indices do not match the engine root graph")
    return feature_store([{
        "smiles": spectrum.smiles, "inchikey": spectrum.metadata.get("inchikey", ""),
        "compound_name": spectrum.metadata.get("compound_name"), "feature_id": spectrum.metadata.get("feature_id"),
        "collision_energy": ce, "precursor_mz": float(spectrum.precursor_mz), "adduct": spectrum.metadata["adduct"],
        "peaks": np.asarray(spectrum.peaks, dtype=np.float32), "bags": rows,
    }], {spectrum.smiles: engine})
