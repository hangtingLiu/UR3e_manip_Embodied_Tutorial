from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "source"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ur3e_pnp.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LeRobot training with logging.")
    parser.add_argument("--config", default="configs/train_cfg/train_smolvla.yaml")
    parser.add_argument("--log-dir", default="logs")
    args, overrides = parser.parse_known_args()
    if overrides and overrides[0] == "--":
        overrides = overrides[1:]

    logger, log_path = configure_logging("train_policy", log_dir=args.log_dir)
    command = ["lerobot-train", "--config_path", args.config, *overrides]
    logger.info("running command: %s", " ".join(command))

    with log_path.open("a", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_file.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise SystemExit(return_code)


if __name__ == "__main__":
    main()
