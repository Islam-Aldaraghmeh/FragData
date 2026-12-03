"""MAGMa fragment candidates for MSnLib spectra and what can be learned from them.

Three layers; each imports only from the ones above it:

    fragments   MSnLib spectra -> MAGMa candidate fragments per peak ("bags")
    intensity   candidate bags -> predicted peak intensities (features, models, training)
    ms3         MS3 scans      -> a contribution score per candidate of an MS2 peak

``paths`` holds every data and result location.
"""
