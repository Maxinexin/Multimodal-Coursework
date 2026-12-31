"""Run the Experiment 2 CLI from the combined repository root."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    project = Path(__file__).resolve().parent / "Experiment2"
    sys.path.insert(0, str(project))
    runpy.run_path(str(project / "main.py"), run_name="__main__")
