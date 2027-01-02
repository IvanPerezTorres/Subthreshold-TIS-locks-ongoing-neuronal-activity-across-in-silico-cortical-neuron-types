"""Settings of the whole study. Everything that is a choice, not a fact, is here."""

TARGET_RATE_HZ = 1.0

# The single synapse of each presynaptic neuron. Kinetics as in Tran et al. 2022 (NeuroImage,
# 10.1016/j.neuroimage.2022.118953). Input is frequent and weak: one input alone never fires the cell.
INPUT_RATE_HZ = 100.0
SYN_TAU1_MS = 2.0
SYN_TAU2_MS = 10.0
SYN_E_MV = 0.0

# Path distance from the soma (um) and the dendrite that holds the synapse. Tran et al. give the first five
# distances. They have no L2/3 basket or chandelier cell and only one L5 type, so those rows are our choice.
SYNAPSE_SITE = {
    "L1 NGC-DA":   (17.6, "dend"),
    "L2/3 PC":     (28.0, "apic"),
    "L4 LBC":      (35.0, "dend"),
    "L5 TTPC2":    (46.6, "apic"),
    "L6 TPC (L4)": (13.7, "apic"),
    "L5 TTPC1":    (46.6, "apic"),   # assumed equal to L5 TTPC2
    "L2/3 LBC":    (35.0, "dend"),   # assumed equal to L4 LBC
    "L2/3 ChC":    (35.0, "dend"),   # assumed equal to L4 LBC
    "L5 LBC":      (35.0, "dend"),   # assumed equal to L4 LBC
    "L5 NBC":      (35.0, "dend"),   # assumed equal to L4 LBC
}

# Numerical settings of paper 1
TEMP_C = 34.0
DT_MS = 0.01
SAMPLING_RATE_HZ = 100_000
ONSET_MS = 3.0             # field starts here; stimulate() of paper 1 pads delay_init (1) + 2 ms
V_INIT_MV = -65.0

DISCARD_MS = 1000.0        # start of every segment left out of rates and phase locking

# Fields: peak of the TIS envelope (V/m). HFS (one 2000 Hz carrier) has the same RMS field.
STUDY_PEAKS = [1.0, 3.0, 5.0, 10.0]      # plus 0, the unstimulated baseline

# True: the field enters as an equivalent membrane current (fast_field.py), with the same voltages 3 to 6 times faster.
# False: NEURON's 'extracellular' mechanism, exactly as in paper 1. run_presynaptic.py --no-fast-field does the same for one run.
FAST_FIELD = True

# Which cells are simulated in detail as stimulated presynaptic neurons, and which form the unstimulated network.
# Any cell of config.CELL_NAMES can be used: 6-10 L2/3 pyramidal, 11-15 L4 large basket, 16-20 and 37-41 L5
# pyramidal (TTPC2, TTPC1), 32-36 L2/3 large basket. cell_list.py adds 42-43 L5 large basket and 44-46 L5 nest basket.
PRESYNAPTIC_CELLS = [16, 17, 18, 19, 20, 37, 38, 39, 40, 41]
BASKET_CELLS = [42, 43, 44, 45, 46]              # L5 large and nest basket cells (cells/), stages *_baskets
NETWORK = [(c, 5) for c in PRESYNAPTIC_CELLS]    # (cell id, copies with their own inputs): 50 L5 pyramidal cells

# Detailed presynaptic runs, only as many as the surrogate needs: (condition, peak) -> neurons per cell model.
# Strong fields carry most of the information (locking grows with the square of the field, so a 40 V/m spike tells as
# much about the law as 16 spikes at 20 V/m or 256 at 10 V/m). 1, 3 and 5 V/m cannot be resolved directly.
PRE_COPIES = {("baseline", 0.0): 3, ("TIS", 10.0): 3, ("TIS", 20.0): 3, ("TIS", 40.0): 3, ("HFS", 40.0): 3}
SEGMENT_S = 60.0

N_INPUTS = 800                           # excitatory presynaptic neurons per postsynaptic neuron
STIMULATED_TYPES = ["L5_TTPC1", "L5_TTPC2", "L5_STPC", "L5_UTPC"]   # map types stimulated first; others follow
N_STIMULATED = [25, 50, 100, 200, 400, 800]
HFS_RUNS = [(10.0, 800)]                 # (peak, stimulated inputs) of the control; at weaker fields it can only do less
SHIFTED_RUNS = [(10.0, 800)]             # (peak, stimulated inputs) of the control whose inputs share no common phase
LARGER_TOTALS = [1600]                   # second experiment, all inputs stimulated, rate held at 1 Hz
NET_SEEDS = 10                           # with connections the unit is one run: 5 runs could never reach p < 0.05
NET_RUN_S = 60.0
POST_DT_MS = 0.025
AXON_CUT_UM = 60.0                       # the postsynaptic axon beyond this path distance is removed

# Connections inside the postsynaptic network: probability that a pair is connected, (from, to), by start of the name.
# Blue Brain microcircuit, "connection_probability" in pathways_anatomy_factsheets_simplified.json (NMC portal; Markram
# et al. 2015, 10.1016/j.cell.2015.09.029). At these values a 50-neuron network gives each neuron about 4 inputs of 800.
CONNECT_PROB = {("L5_TTPC1", "L5_TTPC1"): 0.063, ("L5_TTPC1", "L5_TTPC2"): 0.069,
                ("L5_TTPC2", "L5_TTPC1"): 0.082, ("L5_TTPC2", "L5_TTPC2"): 0.088}

# Which simulated cell type stands in for each presynaptic type of the Blue Brain map (first match wins). With only L5
# pyramidal cells simulated, they stand in for every excitatory input. Inhibitory inputs are never stimulated by
# default, so they only need the 1 Hz baseline, which is written "Poisson".
SURROGATE_TYPE = [("L5_TTPC2", "L5 TTPC2"), ("L5_TTPC1", "L5 TTPC1"), ("L5_STPC", "L5 TTPC1"), ("L5_UTPC", "L5 TTPC1"),
                  ("L23_PC", "L5 TTPC1"), ("L4_PC", "L5 TTPC1"), ("L4_SP", "L5 TTPC1"), ("L4_SS", "L5 TTPC1"),
                  ("L6_TPC", "L5 TTPC1"), ("L6_UTPC", "L5 TTPC1"), ("L6_IPC", "L5 TTPC1"), ("L6_BPC", "L5 TTPC1"),
                  ("", "Poisson")]


def surrogate_type(mtype):
    return next(name for prefix, name in SURROGATE_TYPE if mtype.startswith(prefix))
