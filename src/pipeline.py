import subprocess
import sys


def run_step(script):
    print(f"\n========== Running {script} ==========\n")

    result = subprocess.run(
        [sys.executable, script],
        check=True
    )

    return result.returncode


if __name__ == "__main__":

    steps = [
        "src/ingestion.py",
        "src/transformation.py",
        "src/validation.py",
        "src/database_loader.py"

    ]

    for step in steps:
        run_step(step)

    print("\n========== PIPELINE COMPLETED ==========\n")