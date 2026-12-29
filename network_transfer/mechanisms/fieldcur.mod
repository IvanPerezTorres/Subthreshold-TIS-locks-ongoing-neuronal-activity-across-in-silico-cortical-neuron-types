: Electric field as the equivalent membrane current.
: 'extracellular' solves for vi and ve. With v = vi - ve and a field that the cell does not disturb, the axial currents gain
: sum(ga*(ve_j - ve_i)). That sum enters here as a current, so v is the same and only one equation per node is solved.
: fast_field.py computes k. s is the stimulus waveform (V/m), the same one that xtra gets as stim.

NEURON {
    SUFFIX fieldcur
    NONSPECIFIC_CURRENT i
    RANGE k
    GLOBAL s
}

UNITS {
    (mA) = (milliamp)
    (mV) = (millivolt)
}

PARAMETER {
    k = 0 (mA/cm2)
}

ASSIGNED {
    v (mV)
    i (mA/cm2)
    s (1)
}

BREAKPOINT {
    i = -k*s
}
