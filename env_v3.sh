# Source from the isolated v3 worktree. Reuse the installed read-only inputs.
v3_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$v3_root/env_v2.sh"
cd "$v3_root"
export V3=$BASE/v3 PYTHONUTF8=1 LC_ALL=C.UTF-8
export PYTHONPATH="$PWD:$LAB/env/game-libs:$LAB/src/overcooked/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$V3"/{runs,logs,models}
