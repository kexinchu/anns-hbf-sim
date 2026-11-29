# Combined stage link and bounded pipeline audit

Nine archived complete DeviceDriver executions from haven-stage-link-v1 re-audited with explicit packed-v1 parameters. No new hardware measurements, no fitted parameters, and not a fit/validation split claim. Input trace hashes are in inputs.json; source status files record successful execution.

53 negative checks, including 36 corrupted lifecycle traces that the link-only ledger accepts but full reference rejects. These cover frame/vector/media completion timestamp and unreserved candidate identity; they are trace corruptions, not compiled producer mutations. The previous stage-link-v1 separately archives two compiled link defects. 20/20 HAVEN CTests pass. Media completion is observed input, so no physical media calibration is claimed.

Reproduce: python3 tests/haven_stage_pipeline_contract.py. Legacy default remains fixed 1000 ps; new mode must explicitly provide packed-v1 and positive integer GB/s. Wrong profiles are rejected, never inferred/fitted from the trace. All performance and calibration gates remain closed.
