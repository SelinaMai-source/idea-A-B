import json
import platform
import sys
import shutil
import subprocess
import os
from pathlib import Path


def inspect():
    import torch
    import psutil
    from importlib.metadata import version

    def cmd(c):
        try:
            return subprocess.check_output(
                c, text=True, stderr=subprocess.STDOUT, timeout=15
            ).strip()
        except Exception as e:
            return str(e)

    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "executable": sys.executable,
        "torch": torch.__version__,
        "robot_dependencies": {
            name: version(name)
            for name in ["robomimic", "robosuite", "mujoco", "gym", "numpy"]
        },
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn": torch.backends.cudnn.version(),
        "gpu": [
            {
                "name": torch.cuda.get_device_name(i),
                "total_memory": torch.cuda.get_device_properties(i).total_memory,
                "free_memory": torch.cuda.mem_get_info(i)[0],
            }
            for i in range(torch.cuda.device_count())
        ],
        "nvidia_smi": cmd(["nvidia-smi"])
        if shutil.which("nvidia-smi")
        else "NOT_FOUND",
        "mps_available": torch.backends.mps.is_available(),
        "apple_gpu": cmd(["system_profiler", "SPDisplaysDataType", "-json"])
        if sys.platform == "darwin"
        else None,
        "memory_available_bytes": psutil.virtual_memory().available,
        "load_average": os.getloadavg(),
        "cpu_count": os.cpu_count(),
        "cpu": cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if sys.platform == "darwin"
        else platform.processor(),
        "memory": cmd(["sysctl", "-n", "hw.memsize"])
        if sys.platform == "darwin"
        else cmd(["free", "-b"]),
        "disk": dict(zip(["total", "used", "free"], shutil.disk_usage("."))),
        "remote_gpu": "No configured remote execution host found in current repository scripts/configs; no credential discovery attempted",
        "training_status": "READY_CUDA"
        if torch.cuda.is_available()
        else "BLOCKED_COMPUTE: no accessible NVIDIA/CUDA GPU; MPS is not the validated single-CUDA-worker backend",
        "cpu_threads": 4,
    }


if __name__ == "__main__":
    p = Path("results/environment.json")
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(inspect(), indent=2) + "\n")
    print(p.read_text())
