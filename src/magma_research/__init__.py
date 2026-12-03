"""MSnLib spectra and their MAGMa candidate fragments.

    data        Dataset -> Spectrum -> Peak -> Candidate: what you work with
    fragments   MAGMa and the chemistry it needs: what data.Spectrum.candidates() calls

``data`` uses ``fragments``; ``fragments`` knows nothing about spectra or datasets.
"""
