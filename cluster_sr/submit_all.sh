#!/bin/bash
# Legacy helper: pull the BeeGenn image once, then submit one cluster job per simulation
# listed in <data_sr>/sim_list.txt. Usage: ./submit_all.sh /absolute/path/to/data_sr
#
# The current runbook uses run_array.pbs instead because it is clearer for Stage 0
# acceptance and for split headline arrays. Prefer RUNBOOK.md unless you deliberately
# want one PBS job per simulation.
set -euo pipefail

DATADIR="${1:?usage: submit_all.sh /absolute/path/to/data_sr}"
SIF="$PWD/beegenn_sleep.sif"

module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true
RT=$(command -v apptainer || command -v singularity || true)
: "${RT:?no apptainer/singularity on PATH - run 'module avail' and tell me what is there}"

# Build/cache under $HOME (large quota); the cluster's default /tmp can be too small
# and silently truncates the .sif.
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-$PWD/.aptmp}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-$PWD/.apcache}"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"

if [ ! -f "$SIF" ]; then
  echo "pulling image -> $SIF (with $RT)"
  "$RT" pull "$SIF" docker://giacthephantom/beegenn:sleep
fi
mkdir -p outputs

n=0
while read -r SIM; do
  [ -z "$SIM" ] && continue
  qsub -N "$SIM" -v DATADIR="$DATADIR",SIM="$SIM",SIF="$SIF" run_sim.pbs
  n=$((n + 1))
done < "$DATADIR/sim_list.txt"
echo "submitted $n jobs from $DATADIR/sim_list.txt"
