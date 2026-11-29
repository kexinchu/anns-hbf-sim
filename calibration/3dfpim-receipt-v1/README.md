# Fail-closed external-model input receipt

This increment changes evidence handling only. It does not change simulated timing,
page policy, link accounting, the random-window 5% criterion, or any model parameter.

The previous inventory left an existing JSON receipt untouched after a failed
source check. `red.txt` reproduces this with a controlled Git-command fixture.
The revision check also used an assert, which Python -O removes. The new tool
invalidates an existing output before reading the donor and explicitly raises on
an unexpected revision. Failed source, parse and hash operations leave no receipt.

`green.txt` covers two successful inventories of deliberately incomplete synthetic
inputs and eight negative cases: wrong revision, dirty tracked source, malformed
configuration and missing hashed source, each under ordinary Python and Python -O.
Git responses in this contract are controlled fixtures; this is not a real Git
integrity or physical correctness test. `actual-source.txt` and `inputs.json`
separately record execution against the unchanged pinned public donor.
The 15 placeholders and six missing generated files remain unresolved.

Source search followed the author's publication page https://hunjunlee.github.io/
to https://ieeexplore.ieee.org/document/9923791 . The latter returned a JavaScript
verification page, not paper text. The template's [46-50] references have therefore
not been resolved from the paper in this increment. No geometry is guessed or fit.
This access result does not establish that the paper or parameters are unavailable
elsewhere. Prior build and generator failures remain in 3dfpim-source-audit-v1.

Fit remains empty. hardware_calibrated=false, paper_curve_reproduced=false,
performance_ready=false. This receipt is a source inventory, not calibration.
