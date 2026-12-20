from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence


def load_child_presets(params: List[str]) -> Dict[str, Any]:
    """Declare extra controls understood by the launcher test process.

    Args:
        params: Training selectors consumed by the production preset loader.

    Returns:
        The actual training configuration extended with the test child's output,
        delay and status controls. Production grids still reject those keys.
    """
    from pymarlzooplus.utils.runtime.presets import load_presets

    return dict(load_presets(params), output="", delay=0, exit_code=0)


def write_record(path: Path, record: Dict[str, Any]) -> None:
    """Publish a complete child-process record for the controlling regression test.

    Args:
        path: Per-experiment JSON destination inside the test's temporary directory.
        record: Arguments, process identity, timestamps and optional listening port.

    Returns:
        None: Atomically replaces the JSON record so polling never reads a partial write.
    """
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record), encoding="utf-8")
    temporary.replace(path)


def main(arguments: Sequence[str]) -> None:
    """Act as a tiny training executable with observable arguments and process lifetime.

    Args:
        arguments: Launcher-style configuration flags, 'with', and key=value overrides.
            output is required; delay and exit_code control normal completion. hang and
            spawn_worker create stubborn parent/worker processes for cleanup regression.

    Returns:
        None: Writes start/end records or waits until the launcher stops this process.

    Raises:
        SystemExit: Uses the requested exit_code after successful fixture execution.
    """
    values = dict(
        argument.split("=", 1)
        for argument in arguments
        if "=" in argument and not argument.startswith("--")
    )
    output = Path(values["output"])
    output.mkdir(parents=True, exist_ok=True)
    name = values.get("hypergroup", "direct") + "-" + values.get("seed", "0")
    record_path = output / (name + ".json")
    record: Dict[str, Any] = {
        "arguments": list(arguments),
        "executable": sys.executable,
        "pid": os.getpid(),
        "started": time.monotonic(),
    }
    if values.get("hang") == "True":
        # Ignore graceful termination on POSIX to require escalation for both the
        # training process and its worker. Open sockets expose actual liveness.
        if os.name == "posix":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            record["port"] = listener.getsockname()[1]
            worker = None
            try:
                if values.get("spawn_worker") == "True":
                    worker = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "with",
                            "output=" + str(output),
                            "hypergroup=worker",
                            "hang=True",
                        ],
                        shell=False,
                    )
                write_record(record_path, record)
                while True:
                    time.sleep(1)
            finally:
                if worker is not None:
                    worker.kill()
                    worker.wait(timeout=5)
    else:
        write_record(record_path, record)
        time.sleep(float(values.get("delay", "0")))
        record["ended"] = time.monotonic()
        write_record(record_path, record)
        raise SystemExit(int(values.get("exit_code", "0")))


if __name__ == "__main__":
    main(sys.argv[1:])
