"""Peak: one m/z of a spectrum, with what explains it and what it fragments into."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .spectrum import Spectrum


@dataclass
class Peak:
    mz: float
    intensity: float
    index: int                                                # position in spectrum.peaks
    spectrum: Spectrum = field(repr=False)                    # the spectrum it belongs to
    children: list = field(default_factory=list, repr=False)  # [Spectrum]: scans that isolated this peak and
                                                              # fragmented it again (MS3 scans for an MS2 peak);
                                                              # filled by Dataset

    @property
    def relative_intensity(self) -> float:
        """Intensity divided by the spectrum's strongest peak (base peak = 1)."""
        return self.intensity / self.spectrum.intensity.max()

    @property
    def candidates(self) -> list:
        """[Candidate] for this peak. The first access runs MAGMa for the whole spectrum (about 0.35 s);
        later accesses are instant. MS2 peaks only."""
        return self.spectrum.candidates()[self.index]
