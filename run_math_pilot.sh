#!/usr/bin/env bash
# Independent MATH pilot. "start" waits behind ACL, "status" does not launch work.
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
root=$(dirname "$here")
export CERT_HOME="$root/cert_math_pilot" LAB="$root/v2"
export CERT_BENCHMARK=math CERT_MATH_PILOT=1 CERT_TEXTGRAD_MAX_TOKENS=1536
export CERT_PROMPT_DEPS="$root/cert_run/prompt_deps"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HOME="$root/cache/hf" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export PYTHONPATH="$here" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONUTF8=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$CERT_HOME/tmp/mpl" TMPDIR="$CERT_HOME/tmp" TRITON_CACHE_DIR="$CERT_HOME/tmp/triton"
umask 077
source "$LAB/env/ml/bin/activate"
cmd=${1:-status}
if [[ $cmd != status ]]; then
    [[ $(git branch --show-current) == icml27_cert_rsi_fair ]]
    mkdir -p "$CERT_HOME"/{logs,data,tmp,runs,requests,responses}
fi
preflight() {
    [[ -s "$LAB/models/qwen/model.safetensors.index.json" ]]
    for dep in dspy optuna textgrad; do [[ -d "$CERT_PROMPT_DEPS/$dep" ]]; done
    python -m cert_rsi.pilot --check
}
case $cmd in
    preflight) preflight; exit ;;
    start)
        if [[ ! -e "$CERT_HOME/stop" && ! -e "$CERT_HOME/completed.json" ]]; then
            preflight
            nohup setsid -f bash "$here/run_math_pilot.sh" watch </dev/null >>"$CERT_HOME/logs/watch.log" 2>&1
            sleep 2
        fi
        cmd=status ;;
    watch|status) ;;
    *) echo 'Usage: bash run_math_pilot.sh {status|preflight|start|watch}' >&2; exit 2 ;;
esac
exec python - "$cmd" <<'PY'
"""Single-process supervisor. Only signal children started by this process."""
import ctypes
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess as sp
import sys
import time

HOME = Path(os.environ["CERT_HOME"])
ACL = HOME.parent / "ACL2027" / "runs"
GPU = Path(os.environ["LAB"]) / "gpu.lock"
STATUS = HOME / "watch.json"
QUEUE = HOME / "queue.lock"
STOP = HOME / "stop"
DONE = HOME / "completed.json"
POLL = 10
QUIET = 90
cancelled = False


def held(paths):
    """Observe kernel lock owners without ever taking an ACL lock."""
    locked = set()
    for line in Path("/proc/locks").read_text().splitlines():
        cols = line.split()
        if cols[1] == "FLOCK":
            dev, minor, ino = cols[5].split(":")
            locked.add((os.makedev(int(dev, 16), int(minor, 16)), int(ino)))
    for path in paths:
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        if (st.st_dev, st.st_ino) in locked:
            return path


def smi(query):
    return sp.check_output(
        ["nvidia-smi", "-i", "0", "--query-" + query, "--format=csv,noheader,nounits"],
        text=True, timeout=8,
    ).strip()


def blocker(own_pid=None, gpu_locked=False):
    """Both wait_acl.py and successor queues keep locks across trainer gaps."""
    try:
        # v4 wait/queue locks plus acl_main and any named follow-up queues.
        lock = held(p for p in ACL.glob("*/*.lock") if p.name in {"queue.lock", "wait.lock"})
        if lock:
            return f"ACL lock {lock.relative_to(ACL)}"
        if own_pid is None and not gpu_locked and held([GPU]):
            return "GPU lock held"
        pids = smi("compute-apps=pid").split()
        other = [pid for pid in pids if str(own_pid) != pid]
        if other:
            return "other GPU PIDs " + ",".join(other)
        if own_pid is None:
            free = int(smi("gpu=memory.free"))
            if free < 22528:
                return f"GPU free {free} MiB"
        if shutil.disk_usage(HOME.parent).free < 5 * 1024**3:
            return "disk free below 5 GiB"
    except (OSError, ValueError, sp.SubprocessError) as exc:
        return f"preflight unavailable: {exc}"
    return ""


def state(phase, reason="", **kwargs):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    row = dict(phase=phase, reason=reason, updated=stamp, watcher=os.getpid(), **kwargs)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(row) + "\n")
    tmp.replace(STATUS)
    if (phase, reason) != getattr(state, "last", None):
        print(stamp, phase, reason)
        state.last = phase, reason


def completed():
    if not DONE.exists():
        return False
    result = json.loads(DONE.read_text())
    if not isinstance(result, dict) or not result:
        raise ValueError("incomplete completion record")
    return True


def status():
    alive = bool(held([QUEUE]))
    row = json.loads(STATUS.read_text()) if STATUS.exists() else {"phase": "not started"}
    daemon = row.get("daemon") if alive else None
    print(json.dumps(dict(last=row, watcher_active=alive, stopped=STOP.exists(),
                          completed=completed(), blocked_by=blocker(daemon)), indent=2))


def terminate(child):
    if child is None or child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=12)
    except sp.TimeoutExpired:
        child.kill()
        child.wait()


def spawn(module, logfile, visible):
    owner = os.getpid()

    def die_with_parent():
        # In case the supervisor is killed before it can clean up its children.
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != owner:
            os._exit(1)

    with (HOME / "logs" / logfile).open("a") as output:
        return sp.Popen(
            [sys.executable, "-m", "cert_rsi." + module], stdin=sp.DEVNULL,
            stdout=output, stderr=sp.STDOUT, preexec_fn=die_with_parent,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": visible},
        )


def run_pair():
    server = client = None
    try:
        server = spawn("infer", "gpu.log", "0")
        client = spawn("pilot", "queue.log", "")
        while True:
            rc = client.poll()
            if rc is not None:
                if rc == 0 and completed():
                    STOP.touch()
                    return "complete", ""
                return "failed", f"client exit {rc}, see queue.log"
            if cancelled or STOP.exists():
                return "stopped", "operator request"
            if server.poll() is not None:
                return "failed", f"daemon exit {server.returncode}, see gpu.log"
            cause = blocker(server.pid)
            if cause:
                return "yielded", cause
            state("running", daemon=server.pid, client=client.pid)
            time.sleep(3)
    finally:
        # Give the device back first and allow a short CPU publication grace.
        terminate(server)
        if client is not None and client.poll() is None:
            try:
                client.wait(timeout=12)
            except sp.TimeoutExpired:
                terminate(client)


def watch():
    with QUEUE.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Pilot watcher already active")
            return
        idle = None
        retries = 0
        while not cancelled:
            if completed():
                state("complete")
                return
            if STOP.exists():
                break
            cause = blocker()
            if cause:
                idle = None
                state("waiting", cause)
            else:
                now = time.monotonic()
                if idle is None:
                    idle = now
                state("checking", idle_seconds=int(now - idle))
                if now - idle >= QUIET:
                    idle = None
                    with GPU.open("a") as gpu:
                        try:
                            fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        branch = sp.check_output(["git", "branch", "--show-current"], text=True)
                        if branch.strip() != "icml27_cert_rsi_fair":
                            state("stopped", "wrong branch")
                            return 1
                        # Repeat device checks under the lock, ignoring our own lock.
                        if blocker(gpu_locked=True):
                            continue
                        if STOP.exists() or cancelled or completed():
                            continue
                        phase, reason = run_pair()
                    state(phase, reason)
                    if phase in ("complete", "stopped"):
                        return
                    if phase == "failed":
                        if retries >= 3:
                            return 1
                        time.sleep((30, 90, 300)[retries])
                        retries += 1
            time.sleep(POLL)
        state("stopped", "operator request")


def cancel(*_):
    global cancelled
    cancelled = True


if __name__ == "__main__":
    if sys.argv[1] == "status":
        status()
    else:
        signal.signal(signal.SIGTERM, cancel)
        signal.signal(signal.SIGINT, cancel)
        sys.exit(watch())
PY
