"""Every location the project reads or writes. Change a path here, nowhere else."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = REPO_ROOT / "data"                     # inputs and caches (git-ignored)
MSNLIB_PATH = DATA_DIR / "msnlib" / "20241003_enamdisc_pos_msn.json"
EXAMPLES_DIR = DATA_DIR / "magma_examples"        # one MAGMa example per MS2 spectrum (examples.py)
CACHE_DIR = DATA_DIR / "cache"                    # derived arrays; rebuilt automatically if deleted

RESULTS_DIR = REPO_ROOT / "results"               # everything a run writes (git-ignored)
RUNS_DIR = RESULTS_DIR / "runs"                   # trained models, one file per config hash
FINAL_MODEL_DIR = RESULTS_DIR / "final_model"     # the ensemble saved by the intensity notebook
