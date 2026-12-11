"""Per-molecule result cache: each molecule is computed once and reused by every later run.

One JSON file per molecule, written atomically (a file is either complete or
absent), so an interrupted run keeps everything it finished. Each file carries a
``stamp`` (for example the method version and the model); a file written under a
different stamp is treated as missing, never silently reused.

    order = molecule_order(all_molecules, seed)      # one fixed shuffled order per seed
    picked = order[:200]                             # always contains order[:100]
    results = cached_molecules(cache_dir, picked, compute, stamp)

``compute(missing)`` must yield ``(molecule, payload)`` for every missing
molecule, in any order; ``payload`` is anything JSON can store.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def molecule_order(molecules, seed=0):
    """All molecules in one fixed shuffled order for this seed.

    Take the first N as the N-molecule subset: a smaller subset is then always
    contained in a larger one, so results cached for it are reused.
    """
    ordered = sorted(set(molecules))
    return [ordered[i] for i in np.random.default_rng(seed).permutation(len(ordered))]


def _path(cache_dir, molecule):
    if not _SAFE_NAME.match(str(molecule)):
        raise ValueError(f"Molecule id cannot be used as a file name: {molecule!r}")
    return Path(cache_dir) / f"{molecule}.json"


def write_molecule(cache_dir, molecule, payload, stamp):
    """Store one molecule's payload; the file appears only once it is completely written."""
    path = _path(cache_dir, molecule)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"molecule": molecule, "stamp": dict(stamp), "payload": payload}, allow_nan=False)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def read_molecule(cache_dir, molecule, stamp):
    """The stored payload, or None if it is absent, unreadable or from a different stamp."""
    try:
        saved = json.loads(_path(cache_dir, molecule).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    if not isinstance(saved, dict) or saved.get("molecule") != molecule or saved.get("stamp") != dict(stamp) \
            or "payload" not in saved:
        return None
    return saved["payload"]


def cached_molecules(cache_dir, molecules, compute, stamp, force=False):
    """{molecule: payload} for ``molecules``, computing only the ones not cached yet.

    Every computed molecule is saved as soon as ``compute`` yields it. If ``compute``
    stops early or raises, the molecules finished so far stay cached and the error
    is passed on. ``force=True`` recomputes (and overwrites) all of them.
    """
    molecules = list(molecules)
    if len(set(molecules)) != len(molecules):
        raise ValueError("Molecule ids must be unique")
    found = {}
    if not force:
        for molecule in molecules:
            payload = read_molecule(cache_dir, molecule, stamp)
            if payload is not None:
                found[molecule] = payload
    missing = [m for m in molecules if m not in found]
    if missing:
        expected = set(missing)
        for molecule, payload in compute(missing):
            if molecule not in expected:
                raise ValueError(f"compute returned a molecule that was not requested: {molecule!r}")
            write_molecule(cache_dir, molecule, payload, stamp)
            found[molecule] = payload
        lost = expected - set(found)
        if lost:
            raise RuntimeError(f"compute returned no result for {len(lost)} molecule(s), e.g. {sorted(lost)[0]}")
    return {m: found[m] for m in molecules}
