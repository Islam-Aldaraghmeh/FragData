"""What the MS3 scans say about the MAGMa candidates of an MS2 peak.

    records         a trained model's validation molecules with their MS2/MS3 records
    mixing          one predicted MS3 per candidate; non-negative mixing weights as scores
    bond_score      those scores against the ms-pred / GLACIER bond-score heuristic
    attribution     batch experiment: group weights from nested sub-fragments, all MS3 scans jointly
    molecule_cache  per-molecule result cache (resumable, nested subsets)
"""
