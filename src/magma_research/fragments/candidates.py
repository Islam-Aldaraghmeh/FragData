"""MAGMa candidates for the peaks of an MS2 spectrum.

    Bag        one measured peak: its m/z and its candidates
    Candidate  one structural hypothesis for a peak: a fragment of the molecule as an ion
    Origin     one way MAGMa produces that ion (which atoms, hydrogen shift, charge channel)

``get_candidate_bags(smiles, precursor_mz, mz, adduct)`` returns one ``Bag`` per peak, in peak order.
"""
import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from rdkit import Chem

from .chemistry import canonical_graph, exact_mass, formula_counts, ionic_mass
from .magma import FragmentEngine, ion2mass

SUPPORTED_ADDUCTS = ("[M+H]+", "[M]+")


@dataclass(frozen=True)
class Origin:
    mask: int            # the fragment's atoms as bits over the molecule's atoms
    atoms: tuple         # the same atoms as indices, in MAGMa's atom order of the molecule
    h_shift: int         # hydrogens gained (+) or lost (-) relative to the plain cut
    channel: str         # "source_adduct_retaining" (keeps the adduct proton) | "positive_charge_transfer"
    n_cuts: int          # bonds between the fragment and the rest of the molecule
    bond_score: float    # ms-pred's cost of breaking those bonds; lower = easier
    tree_depth: int      # atom-removal steps from the molecule in MAGMa's fragmentation tree


@dataclass
class Candidate:
    id: str                    # digest of graph + formula + charge
    graph: dict                # the fragment's canonical heavy-atom graph: {"atoms": [...], "bonds": [...]}
    formula: dict              # elemental counts of the ion
    charge: int
    peak_mz: float             # the measured m/z of the peak it explains
    theoretical_mz: float
    origins: list              # [Origin]; several when different cuts give the same ion

    @property
    def atoms(self):
        return self.origins[0].atoms

    @property
    def n_cuts(self):
        return min(origin.n_cuts for origin in self.origins)

    @property
    def bond_score(self):
        return min(origin.bond_score for origin in self.origins)


class Bag(NamedTuple):
    mz: float
    candidates: list     # [Candidate]


def _candidate_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _magma_fragment_graph(engine, fragment_mask):
    """Induce the heavy graph; restore aromaticity only on intact parent rings."""
    parent = Chem.MolFromSmiles(engine.smiles)
    if parent is None or parent.GetNumAtoms() != engine.mol.GetNumAtoms():
        raise ValueError("MAGMa parent atom mapping failed")
    if [a.GetSymbol() for a in parent.GetAtoms()] != list(engine.atom_symbols):
        raise ValueError("MAGMa parent element mapping failed")
    edges = lambda mol: {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    }
    if edges(parent) != edges(engine.mol):
        raise ValueError("MAGMa parent bond mapping failed")

    keep = [i for i in range(engine.natoms) if int(fragment_mask) & (1 << i)]
    indices = {old: new for new, old in enumerate(keep)}
    restored = set()
    for ring in parent.GetRingInfo().BondRings():
        bonds = [parent.GetBondWithIdx(i) for i in ring]
        if all(b.GetIsAromatic() and b.GetBeginAtomIdx() in indices
               and b.GetEndAtomIdx() in indices for b in bonds):
            restored.update(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
                            for b in bonds)
    aromatic_atoms = {i for edge in restored for i in edge}
    atoms = [{"element": engine.atom_symbols[i], "aromatic": i in aromatic_atoms}
             for i in keep]
    bonds = []
    for bond in engine.mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in indices and b in indices:
            aromatic = tuple(sorted((a, b))) in restored
            bonds.append({"i": min(indices[a], indices[b]),
                          "j": max(indices[a], indices[b]),
                          "order": 1.5 if aromatic else bond.GetBondTypeAsDouble(),
                          "aromatic": aromatic})
    return canonical_graph({"atoms": atoms, "bonds": bonds}), keep


def assign_candidates_to_nearest_peak(bags):
    """Assign each exact fragment identity to its nearest already-matched peak.

    Identity means canonical heavy graph + ionic formula + charge, not the
    candidate id. Ties prefer lower m/z, then earlier bag order. Intensities are
    never read, peak locations never change and empty bags are kept. Different
    structures remain alternatives at their winning peak. The input is not
    modified: winners are copies.

    Apply this *after* selecting one scan's peak axis when MAGMa was run once
    on the union of several scans. Existing tolerance matching defines the
    eligible bags; this never introduces an additional match.
    """
    identities, winners = {}, {}
    for index, bag in enumerate(bags):
        mz = float(bag.mz)
        if not np.isfinite(mz) or mz <= 0:
            raise ValueError("Bag m/z values must be finite and positive")
        for position, candidate in enumerate(bag.candidates):
            formula = formula_counts(candidate.formula)
            raw = json.dumps({"graph": candidate.graph, "formula": formula,
                              "charge": candidate.charge}, sort_keys=True)
            if raw not in identities:
                identities[raw] = _candidate_digest({
                    "graph": canonical_graph(candidate.graph),
                    "formula": formula, "charge": candidate.charge,
                })
            identity = identities[raw]
            theoretical_mz = ionic_mass(formula, candidate.charge)
            rank = (abs(mz - theoretical_mz), mz, index, position)
            if identity not in winners or rank < winners[identity][0]:
                winners[identity] = (rank, candidate, theoretical_mz)

    result = [Bag(bag.mz, []) for bag in bags]
    # Iterate by original position so surviving alternatives keep their order.
    for rank, candidate, theoretical_mz in sorted(winners.values(), key=lambda item: item[0][2:]):
        bag = result[rank[2]]
        bag.candidates.append(replace(candidate, peak_mz=float(bag.mz), theoretical_mz=theoretical_mz))
    return result


def _check_inputs(smiles, precursor_mz, mzs, adduct, peak_assignment, mz_tolerance, ppm_tolerance,
                  max_tree_depth, max_broken_bonds, max_boundary_cuts):
    """Everything get_candidate_bags refuses, checked before MAGMa runs."""
    if peak_assignment not in {"all", "nearest"}:
        raise ValueError("peak_assignment must be 'all' or 'nearest'")
    if adduct not in SUPPORTED_ADDUCTS:
        raise ValueError("Supported precursors have adduct [M+H]+ or [M]+.")
    for name, value in (("mz_tolerance", mz_tolerance), ("ppm_tolerance", ppm_tolerance)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for name, value in (("max_tree_depth", max_tree_depth),
                        ("max_broken_bonds", max_broken_bonds),
                        ("max_boundary_cuts", max_boundary_cuts)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if (mzs.ndim != 1 or not np.isfinite(mzs).all() or (mzs <= 0).any()
            or not np.isfinite(precursor_mz) or precursor_mz <= 0):
        raise ValueError("Spectrum m/z values must be finite and positive")

    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        raise ValueError("Invalid precursor SMILES")
    if len(Chem.GetMolFrags(parent)) != 1:
        raise ValueError("Disconnected precursor graphs are unsupported")
    if any(a.GetIsotope() or a.GetAtomicNum() == 1 for a in parent.GetAtoms()):
        raise ValueError("Isotope labels and explicit hydrogen nodes are unsupported")


def get_candidate_bags(smiles, precursor_mz, mz, adduct, *, mz_tolerance=0.005, ppm_tolerance=20.0,
                       max_tree_depth=3, max_broken_bonds=6, max_boundary_cuts=6, peak_assignment="all"):
    """Run MAGMa on a singly charged MS2 spectrum and return one ``Bag`` per peak, in peak order.

    ``smiles`` is the molecule, ``precursor_mz`` the isolated ion's m/z, ``mz`` the peak m/z values
    and ``adduct`` "[M+H]+" or "[M]+". Intensities are not an input: they never select or rank
    candidates.

    Peak order is preserved, including duplicate m/z values and unmatched peaks.
    Every compatible fragment / H-shift / charge-channel hypothesis is matched;
    only equal heavy graph + full ionic formula + charge are merged into one
    candidate, which keeps all its origins.
    peak_assignment="nearest" assigns each identity to only its closest
    eligible peak; "all" keeps it at every peak within tolerance.
    """
    mzs = np.asarray(mz, dtype=float)
    parent_mz = float(precursor_mz)
    _check_inputs(smiles, parent_mz, mzs, adduct, peak_assignment, mz_tolerance, ppm_tolerance,
                  max_tree_depth, max_broken_bonds, max_boundary_cuts)
    engine = FragmentEngine(smiles, max_tree_depth=max_tree_depth, max_broken_bonds=max_broken_bonds)
    tolerance = lambda mz: max(mz_tolerance, ppm_tolerance * mz * 1e-6)
    if abs(engine.full_weight + ion2mass[adduct] - parent_mz) > tolerance(parent_mz):
        raise ValueError("The canonical precursor structure/adduct does not match precursor_mz")
    if not len(mzs):
        return []
    engine.generate_fragments()
    tolerances = np.maximum(mz_tolerance, ppm_tolerance * mzs * 1e-6)
    per_peak = [{} for _ in mzs]
    graph_cache = {}
    added_proton = int(adduct == "[M+H]+")
    inventory = Counter(engine.atom_symbols)
    inventory["H"] = int(engine.total_hs) + added_proton
    channels = (("source_adduct_retaining", added_proton),
                ("positive_charge_transfer", 0))

    for frag_hash, mask, shift_index, mass, score in zip(*engine.get_frag_masses()):
        boundary_cuts = int(engine.score_fragment(int(mask))[0])
        if boundary_cuts > max_boundary_cuts:
            continue
        keep = [i for i in range(engine.natoms) if int(mask) & (1 << i)]
        signed_shift = int(engine.shift_buckets[int(shift_index)])
        neutral = Counter(engine.atom_symbols[i] for i in keep)
        neutral["H"] = int(sum(engine.atom_hs[i] for i in keep)) + signed_shift
        if neutral["H"] < 0 or abs(exact_mass(dict(neutral)) - float(mass)) > 1e-7:
            raise ValueError("MAGMa native mass/formula disagreement")

        for channel, added_h in channels:
            counts = dict(neutral)
            counts["H"] += added_h
            counts = formula_counts(counts)
            if any(n > inventory[element] for element, n in counts.items()):
                raise ValueError("Candidate exceeds the precursor/adduct elemental inventory")
            theoretical_mz = ionic_mass(counts, charge=1)
            matching = np.flatnonzero(np.abs(mzs - theoretical_mz) <= tolerances)
            if not len(matching):
                continue
            if frag_hash not in graph_cache:
                graph_cache[frag_hash] = _magma_fragment_graph(engine, mask)
            graph, atom_indices = graph_cache[frag_hash]
            identity = {**graph, "ionic_formula": counts, "charge": 1}
            candidate_id = "candidate_" + _candidate_digest(identity)
            origin = Origin(mask=int(mask), atoms=tuple(atom_indices), h_shift=signed_shift, channel=channel,
                            n_cuts=boundary_cuts, bond_score=float(score),
                            tree_depth=int(engine.frag_to_entry[frag_hash]["tree_depth"]))
            for index in matching:
                if candidate_id not in per_peak[index]:
                    per_peak[index][candidate_id] = Candidate(
                        id=candidate_id, graph=deepcopy(graph), formula=dict(counts), charge=1,
                        peak_mz=float(mzs[index]), theoretical_mz=theoretical_mz, origins=[])
                per_peak[index][candidate_id].origins.append(origin)
    bags = [Bag(float(mz), [candidates[key] for key in sorted(candidates)])
            for mz, candidates in zip(mzs, per_peak)]
    if peak_assignment == "nearest":
        bags = assign_candidates_to_nearest_peak(bags)
    return bags
