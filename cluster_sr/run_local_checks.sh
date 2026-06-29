#!/usr/bin/env bash
# Run every SR check that does NOT need GeNN/CUDA. Use before uploading configs or
# changing the analysis. The GPU acceptance gate (check_fixed_connectivity.py on real
# outputs) still has to run on the cluster. See RUNBOOK Stage 0.
#
# Examples
#   ./run_local_checks.sh                 # compile + lint + validation suites
#   ./run_local_checks.sh ../data_sr ...  # also audit the given generated config dirs
#   PYTHON=/path/to/python ./run_local_checks.sh
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/.." && pwd)"
cd "$here"

# The patched simulator uses Python 3.10 syntax (`match`). Some local project venvs are
# older than that, so choose an interpreter that can parse every file and run the
# NumPy/Pandas/SciPy/PyTables checks.
check_python() {
  "$1" - <<'PY' >/dev/null 2>&1
import importlib
import sys
if sys.version_info < (3, 10):
    raise SystemExit("need Python >= 3.10")
for mod in ("numpy", "pandas", "scipy", "tables"):
    importlib.import_module(mod)
PY
}

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
  if ! check_python "$PY"; then
    echo "PYTHON=$PY is not usable (need Python >=3.10 plus numpy/pandas/scipy/tables)" >&2
    exit 2
  fi
else
  PY=""
  for cand in python3 "$root/sandbox/.venv/bin/python"; do
    if command -v "$cand" >/dev/null 2>&1 && check_python "$cand"; then
      PY="$cand"
      break
    fi
  done
  if [ -z "$PY" ]; then
    echo "no usable Python found (need Python >=3.10 plus numpy/pandas/scipy/tables)" >&2
    exit 2
  fi
fi

export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-${TMPDIR:-/tmp}/genn_sr_pycache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/genn_sr_mplconfig}"
mkdir -p "$PYTHONPYCACHEPREFIX" "$MPLCONFIGDIR"
echo "Using interpreter $PY"

echo "== py_compile =="
"$PY" -m py_compile ./*.py

echo "== pyflakes (best effort) =="
"$PY" -m pyflakes ./*.py || echo "  (pyflakes not installed; skipped)"

echo "== generator determinism (regenerate twice, compare byte-for-byte) =="
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
# --base must be absolute because we run from cluster_sr/, not the repo root.
gen_args=(--base "$root/t_30_twenty_synapses"
          --n-pairs 2 --rhos 0.0 0.99 --concentrations 1e-6 8e-6 --noises 0 1.4 --n-runs 3)
"$PY" gen_experiment.py --out "$tmp/a" "${gen_args[@]}" >/dev/null
"$PY" gen_experiment.py --out "$tmp/b" "${gen_args[@]}" >/dev/null
"$PY" manifest.py "$tmp/a" --compare-dir "$tmp/b"
"$PY" audit_config.py "$tmp/a" --expected-runs 3 --config primary

echo "== I/O + pooling self-test =="
"$PY" validation.py io

echo "== independent paired-readout anti-echo-chamber self-test =="
"$PY" independent_check.py

echo "== synthetic pipeline validation (slow, ~2 min) =="
"$PY" validation.py synthetic

# Optional: audit any generated config dirs passed on the command line.
for d in "$@"; do
  echo "== audit_config $d =="
  "$PY" audit_config.py "$d"
done

echo
echo "ALL LOCAL CHECKS PASSED"
