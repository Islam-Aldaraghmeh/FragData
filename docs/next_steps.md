# Intensity model: where it stands and how to continue

State as of 2026-10-20, when training was stopped on request. Findings so far:
[intensity_model_report.md](intensity_model_report.md).

## Where we are

Goal: train and evaluate an intensity predictor for MAGMa candidate bags, in
`notebooks/01_intensity_model.ipynb` (all code in `magma_research.intensity`).

Done and saved:

- Data caches (`data/cache/`): raw example join, MAGMa engine SMILES, features (1.8 GB `.npz`),
  splits, similarity arrays. They rebuild automatically if deleted.
- Notebook sections 1-4 (data, bug checks, evaluation protocol, features, debugging checks)
  executed cleanly on a copy.
- 9 of 17 registry runs finished (`results/runs/`): `linear`, `mlp_large`, `mlp`, `gnn`,
  `mlp_shuffled_labels`, `gnn_agg_max`, `gnn_misaligned`, `gnn_fragment_pool`,
  `gnn_original_inputs_misaligned`, plus the LightGBM baseline (`lightgbm-*.txt`).
- **The test set has not been used yet.** All numbers so far are validation.

## Still to do, in order

1. Train the 7 remaining ablations (about 35-40 min with 3 processes): `gnn_agg_mean`,
   `gnn_loss_cos`, `gnn_graph_only`, `gnn_original_inputs`, `gnn_context`, `gnn_reg`, `gnn_deeper`.
2. Pick the final config with `EXP.pick_final(...)` over `FINAL_CANDIDATES` (`gnn`, `gnn_reg`,
   `gnn_deeper`, `gnn_context`; the simplest within 0.002 of the best). The notebook does this itself.
3. Train the `final` group for that name: 2 extra seeds, a scaffold-split run, data-scaling runs at
   10/25/50% (about 30 min).
4. Execute the whole notebook top to bottom (everything cached: about 10 min).
5. Replace the two placeholder cells in the notebook (`ABLATION_PLACEHOLDER`, `SUMMARY_PLACEHOLDER`)
   with conclusions written from the real numbers.

## Commands (from the repository root, with `.venv` active)

Step 1, three parallel processes with 4 torch threads each:

```sh
python -m magma_research.intensity.experiments gnn_agg_mean,gnn_loss_cos --threads 4 > logs_reg1.txt 2>&1 &
python -m magma_research.intensity.experiments gnn_graph_only,gnn_original_inputs --threads 4 > logs_reg2.txt 2>&1 &
python -m magma_research.intensity.experiments gnn_context,gnn_reg,gnn_deeper --threads 4 > logs_reg3.txt 2>&1 &
grep DONE logs_reg*.txt          # each finished run prints one DONE line
```

Steps 2 and 3, find the final name, then train its group (replace `gnn` if another wins):

```sh
python -c "
from magma_research.intensity import experiments as EXP
from magma_research.intensity.metrics import summarize
from magma_research.intensity.workspace import Workspace
data = Workspace.load(verbose=False)
s = {n: summarize(data.evaluate(data.train(EXP.get(n), verbose=False), 'val')).iloc[0]['cos'] for n in EXP.FINAL_CANDIDATES}
print(s, '->', EXP.pick_final(s))"

python -m magma_research.intensity.experiments final --threads 4 --final gnn > logs_final.txt 2>&1 &
# one process trains them one after another; or split the six configs across three processes
# by name: gnn_seed1, gnn_seed2, gnn_scaffold, gnn_frac10, gnn_frac25, gnn_frac50
```

Step 4, execute the notebook and keep its outputs (or open it in VS Code with the `.venv` kernel
and "Run All"):

```sh
python scripts/run_notebook.py notebooks/01_intensity_model.ipynb
```

## Pausing is safe

- Finished runs are never retrained (file name = config hash).
- Every epoch writes `<run>.partial.pt`; interrupting and re-running the same command resumes
  after the last finished epoch with identical results (tested with `kill -9`).
- "Run All" in the notebook trains anything missing, so steps 1-3 can also be done just by running
  the notebook (slower: one model at a time).

## Important notes

- Editing a config in `magma_research/intensity/experiments.py`, or adding, renaming or
  re-defaulting a field of `TrainConfig`, changes its hash and it retrains. Adding new configs is fine.
- Use `DEVICE = "cpu"` (benchmarked faster than MPS here).
