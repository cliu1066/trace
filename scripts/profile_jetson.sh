#!/usr/bin/env bash
# Build and run the CPU vs GPU latency profile on the Jetson (see apps/gpu_profile.cpp).
#
#   scripts/profile_jetson.sh [--max-clocks] [gpu_profile options]
#
#   --max-clocks   lock the clocks at maximum with jetson_clocks for the run, then restore them
#                  (needs sudo). Without it the clocks are left alone, as in normal use. Run both
#                  ways to see how much of the latency is the Jetson lowering its clocks.
#   Everything else goes to gpu_profile, e.g. --iters 500, --hz 0, --synthetic.
#
# Writes results/profile/<time>/: report.txt (tables), profile.csv (every stage), system.txt
# (power mode, clocks and versions: needed to compare runs).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MAX_CLOCKS=0
ARGS=()
for a in "$@"; do
  case "$a" in
    --max-clocks) MAX_CLOCKS=1 ;;
    -h|--help) sed -n '2,13s/^# \{0,1\}//p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done

# JetPack installs nvcc here but does not put it on the PATH.
if ! command -v nvcc >/dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
  export PATH="/usr/local/cuda/bin:$PATH"
fi
command -v nvcc >/dev/null || { echo "nvcc not found: run this on the Jetson, with CUDA from JetPack installed" >&2; exit 1; }
[ -e /etc/nv_tegra_release ] || echo "warning: this does not look like a Jetson" >&2

# Its own build folder: an existing build/ may remember that nvcc was missing.
cmake -S . -B build-profile -DCMAKE_BUILD_TYPE=Release -DTRACE_CUDA=ON
cmake --build build-profile -j"$(nproc)" --target gpu_profile

OUT="results/profile/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"

clocks() {  # current clocks and temperatures, readable without sudo
  local f
  for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq /sys/class/devfreq/*gpu*/cur_freq \
           /sys/class/thermal/thermal_zone*/temp; do
    if [ -r "$f" ]; then echo "$f: $(cat "$f" 2>/dev/null || echo n/a)"; fi
  done
}

CLOCKS_FILE=""
restore_clocks() {
  if [ -n "$CLOCKS_FILE" ] && sudo test -e "$CLOCKS_FILE"; then
    echo "restoring clocks"
    if sudo jetson_clocks --restore "$CLOCKS_FILE"; then
      sudo rm -f "$CLOCKS_FILE"
    else
      echo "could not restore the clocks: run 'sudo jetson_clocks --restore $CLOCKS_FILE' or reboot" >&2
    fi
  fi
}
if [ "$MAX_CLOCKS" = 1 ]; then
  command -v jetson_clocks >/dev/null || { echo "jetson_clocks not found" >&2; exit 1; }
  sudo -v
  CLOCKS_FILE="$(mktemp -u /tmp/trace_clocks.XXXXXX)"
  trap restore_clocks EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  sudo jetson_clocks --store "$CLOCKS_FILE"
  sudo jetson_clocks
fi

{
  echo "date: $(date -Is)"
  echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)$(git diff --quiet HEAD -- 2>/dev/null || echo ' (modified)')"
  echo "max clocks: $MAX_CLOCKS"
  echo "options: ${ARGS[*]:-none}"
  uname -a
  cat /etc/nv_tegra_release 2>/dev/null || true
  nvpmodel -q 2>/dev/null || echo "power mode: nvpmodel -q failed"
  nvcc --version | tail -2
  echo "--- before"; clocks
} > "$OUT/system.txt"

status=0
./build-profile/gpu_profile --csv "$OUT/profile.csv" ${ARGS[@]+"${ARGS[@]}"} 2>&1 | tee "$OUT/report.txt" || status=$?
{ echo "--- after"; clocks; } >> "$OUT/system.txt"

if [ "$status" -ne 0 ]; then
  echo "gpu_profile failed (exit $status); see $OUT/report.txt" >&2
  exit "$status"
fi
echo "results: $OUT/"
