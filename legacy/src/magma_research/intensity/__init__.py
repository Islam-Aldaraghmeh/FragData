"""Intensity prediction from pre-assigned MAGMa candidates.

Modules, in the order data flows through them:

    examples     build the cached MAGMa example of every MS2 spectrum
    raw          load those examples and join them with MSnLib metadata
    graph        root-molecule graphs in MAGMa's own atom order
    features     chemistry-aware candidate / bag / spectrum features (flat arrays)
    splits       molecule- and scaffold-disjoint splits with leakage audits
    metrics      per-spectrum metrics, bootstrap intervals, measured-spectrum references
    baselines    uniform, heuristics, gradient-boosted trees
    model        candidate-scoring networks (linear, MLP, root GNN)
    train        training with early stopping; trained runs cached by config hash
    workspace    Workspace: the loaded dataset; trains and evaluates models on it
    experiments  the registry of configurations, and the command line to train them
    inference    the final ensemble on new spectra
    diagnostics  debugging tools for trained networks
    plots        figures used by the notebook
"""
