# Network transfer: do unstimulated neurons lock to the TIS beat through their inputs?

**Draft code for the second study.** Stimulated presynaptic neurons are simulated as in the first study. Their spikes,
and nothing else, drive detailed neurons that receive no field. The outcome is phase locking to the 20 Hz beat; the
main variable is the number of stimulated inputs. Nothing in the first study's folders is changed.

Every choice is in `settings.py` (cell types, fields, numbers of inputs, run lengths) and `slurm/settings.sh` (cores,
time limit).

## Steps
| Step | Command | What it does |
|---|---|---|
| 1 | `slurm/submit.sh tune` | Strength of one synapse per cell model for 1 Hz, with the full axon |
| 2 | `slurm/submit.sh presynaptic` | Detailed neurons with full axons in the field; saves spike times |
| 1b, 2b | `slurm/submit.sh tune_baskets`, `presynaptic_baskets` | Optional: the same two steps for the L5 basket cells |
| 3 | `python surrogate.py fit` | Fits rate, interval regularity and locking against field, with uncertainty |
| 4 | `slurm/submit.sh tune_post` | Excitatory strength that keeps each postsynaptic cell at 1 Hz, for each number of inputs |
| 5a | `slurm/submit.sh network` | Main experiment: more and more of a fixed number of inputs stimulated, no connections |
| 5b | `slurm/submit.sh larger` | Larger totals, all stimulated, rate held at 1 Hz |
| 5c | `slurm/submit.sh connected` | The main experiment again, with connections among the postsynaptic neurons (MPI) |
| 6 | `python analyse.py [--connected]` | Locking caused by the field, its interval, and the number of inputs needed |

Before step 1, compile the mechanisms with optimisation (`-O2`), in `simulation/` and in `network_transfer/`. Without it the
runs take more than twice as long. Delete the files of an earlier compile first: they are reused without a warning, even
if they were made without `-O2`.

Linux, from the repository folder:

    for d in simulation network_transfer; do
        (cd $d && rm -rf x86_64 && nrnivmodl -incflags -O2 mechanisms)
    done

Windows (PowerShell), where `nrnivmodl` has no `-incflags`:

    $env:MAKEFLAGS = "EXTRA_FLAGS=-O2"
    foreach ($d in "simulation", "network_transfer") {
        cd $d
        Remove-Item mechanisms\*.o, mechanisms\*.cpp, nrnmech.dll -ErrorAction SilentlyContinue
        nrnivmodl mechanisms
        cd ..
    }
    Remove-Item Env:MAKEFLAGS

Then check that all 46 cells are built correctly (a few minutes): `cd network_transfer`, then
`python neuron_setup.py --check`.

Add `--dry-run` after a stage to see the jobs without submitting. Run a stage again after a failure or
a time limit: only what is missing is submitted. A cell that takes over 15 minutes to build ends its job, so that
a stuck build cannot hold a core until the time limit. Results go to `results/network_transfer/`, or to `$TRANSFER_RESULTS`.

`python sample_size.py` gives the spikes needed at each field, for gains that you assume.

`python rate_test.py --cores 8` is a small test for one computer, not a step of the study: two cells at about 1, 5, 10 and 30 Hz,
with 1 V/m at five orientations, recorded at the end of the axon.

## The field of two electrode pairs in 3D (`volume/`)
A separate test, not a step of the study. `volume_field.py` computes the field of each electrode pair in a block of tissue
(40 x 40 x 20 mm, uniform conductivity) and puts a detailed neuron anywhere in it. Each pair keeps its own frequency, so a neuron
gets two fields that differ from place to place. The neurons stand upright, not along the field as in the first study.

| Script | What it does |
|---|---|
| `python volume/shifts.py 16 2.56e-3 shifts/c16.npz [--places]` | How far TIS at 1, 3 and 5 V/m, and both pairs at 2,000 Hz as control, move the spikes at the ends of the axon |
| `TIS_SHIFTS=shifts python volume/silent_neuron.py 1 20 0.73 silent/s1.npz` | A silent L5 pyramidal neuron outside the field, driven by 1,041 such neurons (needs cells 1, 6, 11, 16, 21, 32, 37, 43, 44) |
| `python volume/networks/networks.py results.jsonl` | Two connected networks of simplified neurons, one in the field |

Field values are the peak of the sum of both fields at the center. Checks without NEURON: `python -m pytest tests/test_volume.py`.

## What comes from the first study
Used unchanged from `simulation/`: cell models, myelinated axons, field coupling (`xtra`), field direction along the
main axon, waveforms, 0.01 ms step, 34 °C, spike detection rule. HFS keeps the first study's amplitude (A√2), so it
has the same RMS field as TIS.

Five L5 basket cells are added in `cells/` (ids 42 to 46) from the Blue Brain open data, under a CC BY-NC-SA 4.0 license; see
`cells/README.md`. The first study's cell list does not change. The basket cells get a small constant current, because they
otherwise fire without any input. Stimulated basket inputs are not yet used in step 5.

The field follows each cell's main axon, as in the first study. For another direction, add `--angle` (degrees from the axon) and
`--turn` (degrees around it) to `run_presynaptic.py`. Those runs are saved in `orientations/` and the later steps ignore them.

Two controls run at 10 V/m with all inputs stimulated: `HFS` (no beat) and `SHIFTED` (TIS with a random delay for each
input, so every input is locked but they share no phase).

Different here:
- **Speed:** cells that never get a field (tuning, and the unstimulated neurons) are built without NEURON's `extracellular`
  mechanism, which only the field needs. Single cells then run 5 to 7 times faster and driven neurons about 2.5 times.
  Voltages agree to 0.000001 mV at first. In a strongly driven neuron, rounding differences then grow, as in any such model.
- **Longer axon (test only):** `PresynapticCell(cell, longer_axon_um=12000)` adds straight, myelinated axon along the field to the
  main axon (`long_axon.py`). It needs the fast field. No stage of the study uses it.
- **Field:** it enters as an equivalent membrane current (`fast_field.py`), 3 to 6 times faster than `extracellular`. The voltages
  agree within 0.000001 mV at 40 V/m. `FAST_FIELD = False` in `settings.py`, or `--no-fast-field` for one run, gives the first
  study's own method. `python tests/check_neuron.py fastfield` compares the two.
- **Baseline:** one synapse with 100 weak random inputs per second replaces hundreds of tuned synapses.
- **Seeds:** each neuron has its own input. The first study used seed 123 throughout, which would make a population
  fire together. TIS, HFS and no-field runs of the same neuron share their input, so they are compared in pairs.
- **Phase:** advances evenly in time. The Hilbert phase of the first study gives unrelated spikes a PLV of 0.10.
- **Output:** spike times only. `stimulate()` writes every voltage sample as text, which is too much here.

## Before trusting a result
- In these models, spikes driven by the baseline synapse start about 660 to 830 µm out in the axon and travel back to the soma.
  In real L5 pyramidal cells they start about 35 µm from the axon hillock (Palmer and Stuart 2006,
  https://doi.org/10.1523/JNEUROSCI.4812-05.2006). The field acts mainly on the axon, so this can affect the locking.
- With the Blue Brain connection probabilities, 50 neurons give each other only about 4 of 800 inputs. Step 5c may
  therefore show little; a larger network or a higher probability is a choice still to be made.
- Inputs whose type is not simulated in the field borrow the locking of a type that is (`SURROGATE_TYPE`).
- The surrogate assumes that locking grows with the square of the field (`--free_p` tests that) and that the field
  does not change the rate (`rate_ratio` in `surrogate.json` shows whether it does).
- NEURON must load without its graphical interface. With a display, its window thread can crash a cell build or leave a
  wrong cell without an error. `neuron_setup.py` switches it off and compares every cell with `cell_reference.json`; a
  wrong cell stops the run. Scripts of your own should import `neuron_setup` before `neuron`.
- The ten L5 pyramidal models have ten axons but only four dendritic trees: 37 to 40 share one, 17 to 20 share one, and 16
  and 41 have their own. The postsynaptic axon is cut, so the 50 neurons differ mostly in their inputs. Results hold for
  these models, not for L5 cells in general. Report them for each tree as well.
- With connections, the statistical unit is the whole run, not the neuron.
- `--placeholder` runs use made-up spike trains to test the code. The analysis prints a warning when it meets one.

## Tests
`python -m pytest network_transfer/tests` (seconds, no NEURON needed) and `python tests/check_neuron.py` (minutes).
