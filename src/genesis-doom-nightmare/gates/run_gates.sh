#!/bin/bash
# Power of Ten build gates (Rule 10). Run by build.sh after a successful
# build; any gate failure fails the build. May also be run standalone:
#   bash gates/run_gates.sh
# Gates: no-allocation-in-loops census, Rule 8 directive census,
# gcc -fanalyzer disposition gate, Rule 9 pointer spelling gate.
# The LeakSanitizer test configuration
# is gates/run_lsan.sh (a separate, longer run by design).
cd "$(dirname "$0")/.." || exit 1
rc=0
python3 gates/alloc_loop_gate.py || rc=1
python3 gates/directive_census.py || rc=1
python3 gates/analyzer_gate.py || rc=1
python3 gates/starstar_gate.py || rc=1
if [ $rc -ne 0 ]; then echo "GATES: FAIL"; else echo "GATES: PASS"; fi
exit $rc
