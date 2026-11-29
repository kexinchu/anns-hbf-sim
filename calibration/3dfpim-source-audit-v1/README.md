# 3D-FPIM public-source reproducibility audit

Primary source: https://github.com/SNU-HPCS/3D-FPIM/tree/bd17a3a3c7a6a2ef98beb7a5379e2110f94df706/3DFPIM-NVSim
Pinned commit: bd17a3a3c7a6a2ef98beb7a5379e2110f94df706. No upstream code or physical parameters were modified for either build. Source-file hashes are in inputs.json. The repository README identifies a single-subarray circuit model, not an HBF system simulator.

## Executed checks

- Native macOS make exits 2: GNU bits/stdc++.h is unavailable to Apple Clang. Raw logs retained; no compatibility change was applied.
- The exact git archive compiles on cloudsys01 with Linux/G++ (exit 0). Running the supplied 3D_NAND_128G.cfg exits 255: tech_params/config/parasitic.cfg is missing. This separates portability from missing scientific inputs.
- Running the supplied parameter generator with its supplied example.cfg exits 1 at TEMP = FIXME. Read-only inventory finds 15 placeholders and all six generated input files absent. No placeholder was replaced with a guessed number.
- Wrong revision and modified tracked parameters are both rejected by the inventory tool. Its file-presence field is not a physics-validation verdict. No expression is evaluated by that tool.

## Code interpretation and reuse boundary

SubArray.cpp:394-400 composes non-PIM read latency from precharge, maximum discharge, decoder and sense-amplifier components. That boundary cannot be equated automatically to our EventLab sense-only parameter. Result.cpp:314-315 uses ReferenceReadLatency only in a displayed relative error; static source references do not make that config value a raw hardware measurement dataset.

The supplied 128G configuration uses 64 FlashNumStack and 5748x135168 ForceSubarray, TLC and a 10 us reference. It is not HAVEN's selected 4 KiB/64-block/256-WL configuration. SubArray.cpp:60 uses numStack to form NAND stringLength=numStack+2; directly equating this knob to HAVEN's separate 8-Hi die stack would conflate levels of organization.

Reusable starting points: NAND geometry/RC parameter generation and decoder, precharger, sense-amplifier component formulas. Required before quantitative comparison: populate traceable physical inputs; identify HAVEN's modifications and NeuroSim version/peripheral integration; match read-stage boundaries, dimensions and units; freeze separate fit and validation cases. This donor supplies neither our OCP link/recovery state machines nor a system-level cache/QD reference. Its publicly supplied configuration is not currently executable as a numerical validation reference.

This audit does not prove that author-private inputs or HAVEN source do not exist. All hardware_calibrated, paper_curve_reproduced and performance_ready flags remain false. No donor outputs were used for fitting.

Reproduce the read-only inventory after cloning and checking out the pinned commit:

```sh
python3 scripts/audit_3dfpim_inputs.py /path/to/3D-FPIM /tmp/3dfpim-inputs.json
```

Inventory exit 0 means the source inventory was collected; inspect config_file_presence_complete and the explicit false validation/calibration flags. It is not a successful simulator execution. The tool deliberately rejects changes to tracked donor inputs under the same source receipt; a future populated, separately versioned parameter profile needs its own provenance and validation.
