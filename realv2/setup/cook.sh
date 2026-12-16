#!/usr/bin/env bash
# Python 3.10 is the supported interpreter in the pinned Overcooked pyproject.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
unset PYTHONPATH http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
export NO_PROXY='*'
cd "$LAB"
file=Miniconda3-py310_23.3.1-0-Linux-x86_64.sh
check() { echo "aef279d6baea7f67940f16aad17ebe5f6aac97487c7c03466ff01f4819e5a651  src/$file" | sha256sum --check; }
if [[ ! -x env/py310/bin/python ]]; then
  if ! check 2>/dev/null; then
    curl -fsSL --retry 3 --max-time 300 "https://mirrors.tuna.tsinghua.edu.cn/anaconda/miniconda/$file" -o "src/$file" ||
      curl -fsSL --retry 3 --max-time 300 "https://repo.anaconda.com/miniconda/$file" -o "src/$file"
  fi
  check
  bash "src/$file" -b -p "$LAB/env/py310"
fi
[[ -x env/cook/bin/python ]] || env/py310/bin/python -m venv env/cook
mkdir -p src/overcooked
git -C "$BASE/v1/repos/overcooked_ai" archive 739950a079cdaed5a44fcc662efc40244c205d06 | tar -x -C src/overcooked
for index in https://mirrors.aliyun.com/pypi/simple https://pypi.tuna.tsinghua.edu.cn/simple https://pypi.org/simple; do
  if env/cook/bin/python -m pip install -i "$index" --retries 2 --timeout 60 ./src/overcooked 'pandas==2.2.3' 'numpy==1.26.4' 'gymnasium==1.1.1' 'opencv-python==4.11.0.86'; then break; fi
done
env/cook/bin/python -m pip check
env/cook/bin/python -c 'import overcooked_ai_py, pandas, gymnasium; from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv; print("Overcooked import OK")'
