from pathlib import Path
import subprocess
import sys

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    subprocess.run(
        [sys.executable, "run_pipeline.py", "--only", folder.name, *sys.argv[1:]],
        cwd=folder.parent,
        check=True,
    )
