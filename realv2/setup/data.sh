#!/usr/bin/env bash
# Cache official assets only. No environment steps or downstream model inference.
set -eo pipefail
source /root/autodl-tmp/workdir/env_v2.sh
exec 6>"$LAB/stage-datasets.lock"
flock -n 6 || exit 0
echo $$ > "$BASE/logs/v2-datasets.pid"
trap 'rc=$?; echo "exit=$rc $(date -u +%FT%TZ)"' EXIT
mkdir -p "$LAB/data/meld" "$ALFWORLD_DATA/logic" "$LAB/src"
stage_meld() {
  local rev=e8cedf27b5d2877e198332c957127e16eb214afe split expected path
  for split in train dev test; do
    expected=$(git -C "$BASE/v1/repos/MELD-code" rev-parse "$rev:data/MELD/${split}_sent_emo.csv")
    path="$LAB/data/meld/$split.csv"
    if [[ ! -s "$path" || "$(git hash-object --no-filters "$path")" != "$expected" ]]; then
      if [[ -s "$BASE/datasets/meld/$split.csv" && "$(git hash-object --no-filters "$BASE/datasets/meld/$split.csv")" == "$expected" ]]; then
        cp "$BASE/datasets/meld/$split.csv" "$path.partial" || return 1
      else
        curl --noproxy '*' -fLsS --retry 4 --connect-timeout 15 --max-time 120 "https://raw.githubusercontent.com/declare-lab/MELD/$rev/data/MELD/${split}_sent_emo.csv" -o "$path.partial" || return 1
      fi
      [[ "$(git hash-object --no-filters "$path.partial")" == "$expected" ]] || return 1
      mv "$path.partial" "$path"
    fi
    echo "verified MELD $split $expected"
  done
}
stage_alf() {
  local name file
  python realv2/setup/alf_assets.py || return 1
  for name in json_2.1.2_tw-pddl json_2.1.1_json json_2.1.1_pddl; do
    file="$LAB/src/$name.zip"
    sha256sum "$file"
    python - "$file" "$ALFWORLD_DATA" <<'PY' || return 1
from pathlib import Path
from zipfile import ZipFile
import os,sys
folder=Path(sys.argv[2])
with ZipFile(sys.argv[1]) as archive:
    for entry in archive.infolist():
        if entry.is_dir():
            continue
        file=folder/entry.filename
        if not file.resolve().is_relative_to(folder.resolve()):
            raise ValueError(entry.filename)
        if file.is_file() and file.stat().st_size==entry.file_size:
            continue
        file.parent.mkdir(parents=True,exist_ok=True)
        tmp=file.with_suffix(file.suffix+".partial")
        tmp.write_bytes(archive.read(entry))
        os.replace(tmp,file)
    print("extracted",len(archive.infolist()),"entries")
PY
  done
  cp "$LAB"/env/alf/lib/python3.12/site-packages/alfworld/data/alfred.{pddl,twl2} "$ALFWORLD_DATA/logic/"
  find "$ALFWORLD_DATA" -name game.tw-pddl | wc -l
}
stage_vl() {
  for attempt in {1..4}; do
    if python -c 'from realv2.fetch import fetch; fetch("Qwen/Qwen2.5-VL-7B-Instruct","cc594898137f460bfe9f0759e9844b3ce807cfb5","models/qwen-vl")'; then return 0; fi
    sleep 20
  done
  return 1
}
failed=0
stage_meld || { echo "MELD cache incomplete"; failed=1; }
if [[ "${1:-}" != --datasets ]]; then
  exec 7>"$LAB/stage-data.lock"
  flock -n 7 || { echo "Model cache is already running"; exit 1; }
  stage_vl >>"$BASE/logs/v2-vl.log" 2>&1 &
  vl=$!
fi
stage_alf || { echo "ALFWorld cache incomplete"; failed=1; }
if [[ -n "${vl:-}" ]]; then wait "$vl" || failed=1; fi
exit "$failed"
