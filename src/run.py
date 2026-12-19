import subprocess
import sys
import os


def main():
    commands = [
        ["-m", "unittest", "discover", "-s", "tests", "-v"],
        ["-m", "src.final_model"],
        ["-m", "src.predict"],
        ["score.py", "--predictions", "validation_predictions.csv",
         "--december-predictions", "december_predictions.csv"],
        ["-m", "experiments.error_analysis"]
    ]

    env = {**os.environ, "MPLBACKEND": "Agg"}

    for command in commands:
        subprocess.run(
            [sys.executable, *command],
            check=True,
            env=env
        )

    print("Complete pipeline executed successfully!")


if __name__ == "__main__":
    main()