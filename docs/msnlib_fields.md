# MSnLib field reference

## What the fields mean

Each JSON line represents one library spectrum. The first line is a **protonated propranolol** record. Some fields are lists because this record combines 81 source scans from a complete MSⁿ fragmentation forest. Because it is an MS² record, it does not contain the four MSⁿ-chain fields that appear on MS³+ records; those are documented separately below.

#### Compound identity and provenance

| Key | Example from the first spectrum | Meaning |
|---|---|---|
| `compound_name` | `propranolol` | Common name of the measured compound. |
| `formula` | `C16H21NO2` | Neutral molecular formula. |
| `exact_mass` | `259.157229` | Exact monoisotopic mass of the neutral molecule. |
| `smiles` | `CC(C)NCC(O)COc1cccc2ccccc12` | Compact text representation of the molecular structure. |
| `inchi` | `InChI=1S/C16H21NO2/...` | Standardized, detailed chemical-structure identifier. |
| `inchikey` | `AQHHHDLHHXJYJD-UHFFFAOYSA-N` | Short, searchable hash derived from the InChI. |
| `adduct` | `[M+H]+` | Ion detected after the molecule gained a proton. |
| `description` | `MCEDRUG` | Short name of the source compound library (the FDA-approved drug collection). |
| `acquisition` | `Commercial` | Provenance category recorded for the compound/library. |
| `dataset_id` | `MSV000094528` | Identifier of the parent MassIVE dataset. |
| `feature_id` | `...G14... msn trees:5` | Internal MZmine feature label tying the entry to its source file and MSⁿ forest. |
| `datacollector` | `Corinna Brungs` | Person who collected the data. |
| `investigator` | `Tomas Pluskal` | Principal investigator recorded for the dataset. |

#### Measurement and processing

| Key | Example from the first spectrum | Meaning |
|---|---|---|
| `softwaresource` | `mzmine3` | Software used to process/export the spectrum. |
| `instrument` | `Orbitrap ID-X` | Specific mass-spectrometer model. |
| `instrument_type` | `Orbitrap` | General analyzer family. |
| `ion_source` | `ESI` | Electrospray ionization was used to form ions. |
| `polarity` | `+` | Positive-ion mode. |
| `charge` | `1` | The precursor ion carries one positive charge. |
| `precursor_mz` | `260.164505` | Mass-to-charge ratio of the ion selected for fragmentation. |
| `ms_level` | `2` | Stored as an MS² spectrum; here it is a pseudo-MS² made from an MSⁿ forest. |
| `fragmenation_method` | `HCD` | Higher-energy collisional dissociation; the key is misspelled in the source data. |
| `collision_energy` | `[20, 15, 60, 40, 30]` | Collision-energy settings represented among the merged scans; the unit is not encoded in this JSON. |
| `isolation_window` | `1.200000...` | Width of the precursor-selection window in m/z units. |
| `rt` | `0.771041...` | Retention time recorded for the feature; its unit is not stated in the JSON. |
| `ims_type` | `none` | No ion-mobility separation was used. |
| `feature_ms1_height` | `148454224` | Height/intensity of the precursor feature in the MS¹ data, in instrument abundance units. |
| `merge_type` | `ALL_MSN_TO_PSEUDO_MS2` | MZmine combined the full MSⁿ forest into one pseudo-MS² spectrum. |
| `scan_number` | 81 scans: `[208, 239, ..., 802]` | Source scan numbers combined into this entry. |
| `usi` | 81 `mzspec:...` identifiers | Universal Spectrum Identifiers that point to those source scans. |

#### Additional fields on MS³ and higher records

These keys are top-level fields in the original JSON, but `Spectrum.from_record()` retains them inside `spectrum.metadata`. This example is propranolol MS⁴ scan 265.

| Key | MS⁴ example | Meaning |
|---|---|---|
| `msn_precursor_mzs` | `[260.163818, 183.080338, 155.085327]` | Ordered precursor-ion path. The last value is the peak selected from the MS³ parent to produce this MS⁴ spectrum. |
| `msn_collision_energies` | `[15, 40, 60]` | Collision energy used at each corresponding fragmentation step. |
| `msn_fragmentation_methods` | `[HCD, HCD, HCD]` | Fragmentation method used at each step. |
| `msn_isolation_windows` | `[1.2, 2.0, 2.2]` | Precursor-isolation-window width used at each step. |

#### Peaks and quality

| Key | Example from the first spectrum | Meaning |
|---|---|---|
| `num_peaks` | `86` | Number of fragment peaks in the final spectrum. |
| `peaks` | first pair: `[41.03848, 2589848.37]` | List of `[fragment m/z, intensity]` pairs. |
| `precursor_purity` | `1.0` | Fraction of signal in the isolation window attributed to the precursor; `1.0` means 100%. |
| `quality_chimeric` | `PASSED` | The spectrum passed the check for substantial co-isolation of other precursor ions. |
| `quality_explained_signals` | `0.82558` | About 82.6% of fragment signals can be assigned a chemically possible subformula. |
| `quality_explained_intensity` | `0.97529` | Those explained signals account for about 97.5% of the total fragment intensity. |

The quality-field interpretations follow the [MZmine spectral-library documentation](https://mzmine.github.io/mzmine_documentation/module_docs/io_spectral_library_export/spectral_library_generation.html); the merge labels are described in the [MSnLib dataset record](https://zenodo.org/records/15683662).

### Interpreting the unique string values

These counts describe distinct **text labels**, not distinct spectra—and not always distinct compounds.

- **Dataset-wide constants:** `Commercial` says the compounds came from a commercial collection; `MCEDRUG` names that collection; `MSV000094528` is its MassIVE dataset ID. `Corinna Brungs` is the data collector and `Tomas Pluskal` the investigator. All entries were processed with `mzmine3`, measured by positive-mode (`+`) electrospray ionization (`ESI`) on an `Orbitrap ID-X`, using `HCD` fragmentation and no ion mobility (`ims_type = none`).
- **Adducts:** `M` means the molecule, while `+H`, `+NH4`, and `+Na` mean an attached proton, ammonium, or sodium ion. `-H2O` and `-2H2O` indicate loss of one or two water molecules. Thus `[M+H]+` is protonated M, `[M+H-H2O]+` is protonated M after one water loss, and `[M]+` is the molecular ion with no added adduct written.
- **Compound identity:** `compound_name` is the human-readable name; `formula` gives elemental composition; `SMILES` and `InChI` encode structure; and `InChIKey` is a searchable hash of the InChI. Their counts differ because isomers can share a formula, names can be aliases, stereochemistry may differ, and some structures may have repeated or missing representations.
- **`feature_id`:** identifies an acquired MZmine feature/MSⁿ forest, not a unique molecule. One feature can produce many records at different MS levels, energies, and merge modes.
- **Merge modes:** `SINGLE_BEST_SCAN` keeps one representative scan; `SAME_ENERGY` merges repeated scans acquired at one energy; `ALL_ENERGIES` merges spectra across collision energies; and `ALL_MSN_TO_PSEUDO_MS2` combines the full MSⁿ forest into one pseudo-MS² spectrum.
- **Chimeric status:** `PASSED` means the precursor-purity check passed. `CHIMERIC` flags likely co-isolation and fragmentation of one or more additional precursor ions, so those peaks should be interpreted more cautiously.

> Backslashes visible in copied output before `_`, `+`, or `@` are Markdown escaping and are not part of the stored values.
