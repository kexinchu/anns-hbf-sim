# Extended matrix: incomplete, not an acceptance pass

Expanded fixed-seed workloads expose a CPU runtime limit in the batch comparator at 32 jobs, slots=32, page QD=64, u8-100. Local full CHECK and remote sanitizer/device CHECK both exceeded their original 120-second per-case host execution limit. The old harness did not retain partial stdout on timeout; this limitation is explicit. The new uncommitted matrix harness retains timeout data and is being validated with a separately recorded 600-second CPU budget. Simulation parameters, inputs, arrival behavior and acceptance criteria are unchanged.

The same complete input on the existing indexed executable exited 0 and its 32 results exactly equal the completed bounded CHECK path. The bounded trace also passes the independent frame/queue/admission/scalar reference. This is one completed case, not completion of the 12-case matrix or external calibration.

A separately capped diagnostic run advances simulated time from 1000 ps to 322250 ps over 9000 observed events, then stops at its 10000-event diagnostic cap. A CPU sample concentrates in EventQueue / DeviceDriver pump and prior_sense probing. This suggests event-processing overhead, and contradicts claiming that the observed timeout alone proves deadlock. Precise event/notification attribution remains open; no scheduling or retry semantic changes were made.

Raw complete traces, input, diagnostic output/source and stack sample are retained. The original four random-window steady-state failures remain untouched. All performance/calibration gates remain closed.
