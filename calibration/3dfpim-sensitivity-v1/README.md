# Donor parameter sensitivity: unresolved transfer-gate length

Pinned donor: SNU-HPCS/3D-FPIM bd17a3a3c7a6a2ef98beb7a5379e2110f94df706.
Three actual Calculate.py executions use separately stored **synthetic** configurations.
These numbers are mathematical fixtures, not measured geometry, HAVEN parameters,
a fitted profile, or a proposal to fill the donor's 15 missing physical inputs.
The upstream tracked files remain untouched; each execution has its own directory.

## Observed mechanism

- Base: L_g = L_g_tr = 30 nm.
- Change only L_g_tr to 60 nm: all six generated files are byte-for-byte unchanged.
- Change only L_g to 60 nm: both flCapGc and trCapGc double.
- All three generator processes exit 0. Original placeholder inputs remain incomplete.

Calculate.py reads L_g_tr at line 23, but both four-layer capacitance expressions
use L_g at lines 92-102. The six generated capacitance values agree with an
independent series-coaxial calculation using **L_g**. If trCapGc is intended to
use the separately exposed L_g_tr, two of the three results disagree (factors
1/2 and 2). This conditional interpretation needs confirmation; we do not silently
patch the donor or assert a proven physical bug. SubArray.cpp lines 102-106 and
171-173 consume trCapGc for string/select-line loading, so a mismatch can propagate
into circuit latency and energy, rather than being a cosmetic unused output.

The independent reference sums voltage drops across four concentric dielectric
shells; it does not execute or import the donor equations. The regression preserves
this discrepancy explicitly, not as a calibration pass. 24 corruptions (2x,
zero, NaN, boolean for every emitted gate capacitance) are rejected. It is a
bounded formula/sensitivity check, not a complete circuit validation.

## HAVEN crosswalk and limits

Primary paper: https://arxiv.org/html/2603.01175v1 , Table 1 and section 3.2.
Table 1 supplies a 145 nm VC hole diameter and 248 nm hole pitch. Those are not
sufficient to identify the donor's macaroni filler radius r_f, silicon thickness,
four dielectric thicknesses, and two honeycomb coordinates W_f/H_f. Setting
r_f = 145/2 nm would conflate filler with the whole hole. Likewise, HAVEN's
8-Hi die stack is not the donor FlashNumStack NAND string length. No such mapping
has been applied. The 7 nm peripheral tier plus 22 nm under-array tier also needs
HAVEN's NeuroSim integration, not just a changed donor process-node scalar.

No fit data were used. The code can now reproduce a concrete donor-model limitation;
missing geometry, timing boundaries and external validation remain open.
All hardware_calibrated / paper_curve_reproduced / performance_ready flags are false.

Reproduce with a Python environment containing numpy:

    python scripts/probe_3dfpim_sensitivity.py /path/to/pinned/3D-FPIM /new/output/path
    python tests/3dfpim_sensitivity_contract.py

The second command audits this committed evidence; it requires no donor or network.
