#!/bin/bash
# LeakSanitizer test configuration (Power of Ten Rule 10 gate wiring).
# Builds the tree in a scratch copy with -fsanitize=leak via a gcc shim
# (build.sh invokes gcc by name; the shim appends the sanitizer flag, so
# no source or build file is altered), then runs u16_check and a
# threads-10 trainer smoke from the sanitizer build. Any leak report or
# nonzero exit fails the gate. Usage:
#   bash gates/run_lsan.sh [scratch-dir]
# Default scratch dir: /tmp/carl-lsan-build. The WAD is the battery's
# pinned Freedoom copy, read only.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BASE_DIR="${1:-${TMPDIR:-/tmp}}"
WAD="${2:-${CARL_WAD:-freedoom1.wad}}"
if [ ! -f "$WAD" ]; then
  echo "LSAN GATE: FAIL (WAD not found: $WAD; pass path as 2nd arg or CARL_WAD env)"
  exit 1
fi
mkdir -p "$BASE_DIR"
SCRATCH="$(mktemp -d "$BASE_DIR/carl-lsan-XXXXXX")" || exit 1
trap 'rm -rf "$SCRATCH"' EXIT
mkdir -p "$SCRATCH/shim"
cat > "$SCRATCH/shim/gcc" <<'EOF'
#!/bin/bash
exec /usr/bin/gcc -fsanitize=leak "$@"
EOF
chmod +x "$SCRATCH/shim/gcc"
cp -a "$ROOT" "$SCRATCH/tree"
cd "$SCRATCH/tree" || exit 1
# The shim build also runs the fast gates through build.sh; the analyzer
# gate under the shim would analyze with the sanitizer flag appended,
# which is harmless but slow, and the fast gates have their own run.
# Build the products directly here by invoking build.sh with the gates
# step's inputs present; gate results in this configuration are read
# from the normal (non-sanitizer) gate run.
PATH="$SCRATCH/shim:$PATH" ./build.sh > "$SCRATCH/build.log" 2>&1
bexit=$?
echo "lsan build exit: $bexit"
if [ $bexit -ne 0 ]; then echo "LSAN GATE: FAIL (build)"; exit 1; fi
mkdir -p "$SCRATCH/u16scratch"
./build/linux/u16_check "$SCRATCH/u16scratch" > "$SCRATCH/u16_check.log" 2>&1
uexit=$?
echo "lsan u16_check exit: $uexit"
grep -q "U16 CHECK: PASS" "$SCRATCH/u16_check.log" || uexit=1
./build/linux/hs_doom_genesis --wad "$WAD" --skill 1 --episodes 3 --threads 10 --headless --save-dir "$SCRATCH/smoke-t10" > "$SCRATCH/smoke_t10.log" 2>&1
sexit=$?
echo "lsan smoke exit: $sexit"
grep -q "VERIFIED" "$SCRATCH/smoke_t10.log" || sexit=1
if grep -q "LeakSanitizer" "$SCRATCH/u16_check.log" "$SCRATCH/smoke_t10.log"; then
  echo "LSAN GATE: FAIL (leak report present)"
  exit 1
fi
if [ $uexit -ne 0 ] || [ $sexit -ne 0 ]; then echo "LSAN GATE: FAIL"; exit 1; fi
echo "LSAN GATE: PASS"
