"""Create or replace src/magma_research/data/split.json from a config file.

    python scripts/make_split.py configs/split_config.json

The config says which MSnLib files to use ("files", relative to the repository), which
molecules count ("adducts": a molecule is included if it has an MS2 scan with one of them),
how to divide them ("fractions", e.g. {"train": 0.8, "val": 0.1, "test": 0.1}) and the "seed".
Molecules (first InChIKey block) are shuffled with the seed and cut by the fractions, so
every scan of a molecule lands in one part. The config is stored in split.json too, and
Dataset reads the files listed there.
"""
import json
import sys
from pathlib import Path

import numpy as np

from magma_research.data.dataset import REPO_ROOT, SPLIT_PATH


def find_molecules(files, adducts):
    """Sorted molecule ids with at least one SINGLE_BEST_SCAN MS2 scan in one of ``adducts``."""
    molecules = set()
    for file in files:
        with (REPO_ROOT / file).open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if (record.get("merge_type") == "SINGLE_BEST_SCAN" and record.get("ms_level") == 2
                        and record.get("adduct") in adducts and record.get("inchikey")):
                    molecules.add(record["inchikey"][:14])
    return sorted(molecules)


def make_split(config):
    """{"config": config, part: [molecule id, ...] for each part in config["fractions"]}."""
    fractions = config["fractions"]
    if abs(sum(fractions.values()) - 1) > 1e-9:
        raise ValueError(f"fractions must add up to 1, not {sum(fractions.values())}")
    molecules = find_molecules(config["files"], config["adducts"])
    shuffled = [molecules[i] for i in np.random.default_rng(config["seed"]).permutation(len(molecules))]
    ends = np.rint(np.cumsum(list(fractions.values())) * len(molecules)).astype(int)
    starts = np.concatenate([[0], ends[:-1]])
    return {"config": config, **{part: sorted(shuffled[a:b]) for part, a, b in zip(fractions, starts, ends)}}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    split = make_split(json.loads(Path(sys.argv[1]).read_text()))
    SPLIT_PATH.write_text(json.dumps(split, indent=0))
    print(f"wrote {SPLIT_PATH.relative_to(REPO_ROOT)}:",
          ", ".join(f"{part} {len(ids)}" for part, ids in split.items() if part != "config"), "molecules")
