# L5 basket cells from the Blue Brain Project

Five rat somatosensory cortex models, kept apart from the first study's cells in `simulation/cells/`.

| Cell id | Model | Type | Axon (mm) | Share of axon length with myelin |
|---|---|---|---|---|
| 42 | L5_LBC_cNAC187_1 | large basket | 25.8 | 0.87 |
| 43 | L5_LBC_cNAC187_5 | large basket | 11.5 | 0.86 |
| 44 | L5_NBC_cNAC187_1 | nest basket | 12.7 | 0.89 |
| 45 | L5_NBC_cNAC187_2 | nest basket | 20.7 | 0.92 |
| 46 | L5_NBC_cNAC187_3 | nest basket | 22.9 | 0.77 |

The myelin is not in the original models. The first study's code (`editMorphology_myelin.hoc`) adds it.

**Source:** Neocortical Microcircuit Collaboration Portal (Markram et al. 2015, https://doi.org/10.1016/j.cell.2015.09.029),
version 1.0.11, downloaded on 2026-12-29 from the Blue Brain open data bucket:
`https://openbluebrain.s3.us-west-2.amazonaws.com/Portals/nmc-portal/assets/documents/static/METypes/<type>/<model>.zip`,
where `<type>` is `L5_LBC_cNAC` or `L5_NBC_cNAC`.

**Holding current:** with the full axon, these cells fire at 11 to 23 Hz without any input. `presynaptic.py` therefore gives
each one the constant current that Blue Brain supplies with the model (first number in `current_amps.dat`, -0.04 to
-0.06 nA into the soma). With it they are silent without input. The cells of the first study get no such current.

**License:** CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/), Copyright (c) 2015 EPFL-BBP. See
`LICENSE` in each folder. It allows non-commercial use with attribution, and changed versions must carry the same license.
The license of the rest of this repository does not apply to these folders.

**Changes:** the call to `replace_axon()` in `template.hoc` is switched off, as in the first study, so that the
reconstructed axon is kept. The folders `hoc_recordings/` and `python_recordings/` (empty) are left out. The channels come
from `simulation/mechanisms/`, not from the `mechanisms/` folders here.

**Not included** from the same ten models: L5_LBC_cNAC187_2 (no axon branch is thick enough for myelin, and it crashes),
L5_LBC_cNAC187_3 (its axon fires, but the spike in the soma stays below 0 mV, so the first study's spike rule never counts
it), L5_LBC_cNAC187_4, L5_NBC_cNAC187_4 and L5_NBC_cNAC187_5 (axons mostly too thin for myelin).
