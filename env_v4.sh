# The default environment is CPU only. The handoff worker unmasks the device after release.
here_v4=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$here_v4/env_v3.sh"
export CUDA_VISIBLE_DEVICES="" V4="$BASE/v4"
export PYTHONPATH="$PWD:$V4/deps:$LAB/env/game-libs:$LAB/src/overcooked/src"
mkdir -p "$V4"/{logs,runs,deps}
