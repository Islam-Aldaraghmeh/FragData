"""The simple object layer: a Dataset of Spectrum objects, made of Peaks, each with its Candidates.

    d = Dataset("train")            # MS2 spectra of the training molecules
    s = d[2]                        # a Spectrum
    s.ms_level, s.mz, s.intensity   # what it is, and its peaks as arrays
    p = s.peaks[5]                  # a Peak: p.mz, p.intensity
    p.candidates                    # MAGMa's hypotheses for it (Candidate objects; MS2 only)
    p.children                      # the MS3 scans that isolated this peak
    plot_spectrum(s)

STUBS: the classes and their methods are laid out for review; the bodies are not written yet.
Each stub names the existing function that already does that work.
"""
from .candidate import Candidate
from .dataset import Dataset
from .peak import Peak
from .plot import plot_candidates, plot_molecule, plot_spectrum
from .spectrum import Spectrum
