"""MSnLib spectra, their MAGMa candidate fragments, and an intensity model over them.

    data                 Dataset -> Spectrum -> Peak -> Candidate: what you work with
    fragments            MAGMa and the chemistry it needs: what data.Spectrum.candidates() calls
    features             featurize(spectrum): one MS2 spectrum's candidates as arrays
    featurized_dataset   FeaturizedDataset(dataset): every spectrum featurized; .batch(ids) -> model.Batch
    model                IntensityModel: scores every candidate, peaks = logsumexp of their candidates

Imports only go down that list's dependencies: model knows nothing about spectra,
fragments knows nothing about datasets.
"""
