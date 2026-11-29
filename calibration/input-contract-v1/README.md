# Fail-closed experiment input contract

This is a local fixture-input contract, not an OCP wire encoding requirement or a change
to device recovery semantics. Model timings, scheduling, address mapping and link versions
are unchanged. No performance or physical calibration gate is opened.

Three red cases at source 0d664b3 returned exit 0 and a success summary:

1. turnover stdin `0 junk` silently truncated the requested workload;
2. turnover bytes argument `4294967552` narrowed to unsigned 256;
3. online stdin `0 4294967296` silently discarded the overflowing final candidate at EOF.

Raw old stdout/stderr and argv/stdin are preserved in `red.json` and `*.before.*`.
The updated parser accepts only full ASCII decimal tokens, checks bounds before narrowing,
and validates the entire stream before initializing the simulator. Leading zeroes remain
legal; no sign, hex notation, suffix, decimal point, Unicode digit or embedded NUL is legal.
Online job and candidate count bounds are checked before insertion.

I/O failures require a separate check: a small synchronized-stdin C++ probe reading a directory
FD on macOS observed `std::cin.bad()=0`, `std::cin.eof()=1`, `ferror(stdin)=1`.
The pre-check executables rejected this as an empty input; they did not distinguish the I/O
failure. `io-observation-before-check.json` records that observation. Final executables check
both stream state and the stdio error bit. POSIX directory-FD cases require an explicit
input-stream error and no output/admission. This is not a claim to inject every possible
mid-stream hardware I/O failure.

Independent checks:

- Python regex + arbitrary precision integer reference classifies invalid tokens independently
  of C++ `from_chars`; 77 lexical/resource/count cases must fail with no stdout or initialization.
- Two real POSIX read errors must fail before simulation (79 negatives total on macOS/Linux).
- Seven canonical vs whitespace/leading-zero cases must have identical full stdout/stderr.
- Those seven canonical outputs are also compared to the pre-change executables, including
  all three payload layouts and the maximum online fixture ID 1023.
- Linux executables link the existing fully ASan/UBSan-instrumented EventLab library; its
  fingerprint is recorded. These are CPU checks, not A6000/HBM measurements.

Initial 77-case runs preceded the explicit stdio error-bit addition. They are retained separately
from final 79-case runs. CTest registers `input_contract`; CI also runs it in the full-library
sanitizer stage and uploads its artifacts. Failed inputs cannot produce a valid curve or an
ANNS result, and a test verdict is invalid until every case has passed.

Final observed results: local CHECK CTest passed; 79 negative cases and seven spelling
comparisons passed on both macOS and Linux ASan/UBSan. All seven valid stdout/stderr pairs
are byte-identical across hosts. The local final run additionally matches all seven against
the original executables. Three existing component tests (turnover, online, payload state)
also passed before the stdio-only check; the final input contract was rerun after that check.
No ASan/UBSan failure was reported. This validates these inputs and paths, not arbitrary
streams, all device protocol behavior, or hardware timing.
