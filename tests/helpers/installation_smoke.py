from __future__ import annotations

import argparse
import email
import importlib.metadata
import json
import re
import sys
from pathlib import Path
from typing import Dict, List
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.version import Version


def wheel_requirements(directory: Path) -> List[str]:
    """Read normalized dependency metadata from exactly one built project wheel.

    Args:
        directory: Output directory from the build with or without a display.

    Returns:
        List[str]: Sorted runtime requirement expressions, including Python markers.
    """
    wheels = list(directory.glob("*.whl"))
    assert len(wheels) == 1, wheels
    with ZipFile(wheels[0]) as archive:
        names = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA")]
        assert len(names) == 1, names
        metadata = email.message_from_bytes(archive.read(names[0]))
    return sorted(str(Requirement(item)) for item in metadata.get_all("Requires-Dist", []))


def verify_installation(
    without_display: Path,
    with_display: Path,
    source: Path,
) -> Dict[str, object]:
    """Validate the actual installed wheel and its resolved runtime dependency graph.

    Args:
        without_display: Wheel directory built with DISPLAY unset.
        with_display: Wheel directory built under a real Xvfb display.
        source: Checkout root that must not supply the imported production package.

    Returns:
        Dict[str, object]: Installed origins, package versions, and metadata checks.
        Assertions fail on duplicate OpenCV distributions or missing runtime constraints.
    """
    import cv2
    import pyro
    import torch

    import pymarlzooplus

    origin = Path(pymarlzooplus.__file__).resolve()
    assert source.resolve() not in origin.parents, origin
    expected = wheel_requirements(without_display)
    assert expected == wheel_requirements(with_display), "DISPLAY changed wheel requirements"
    installed = sorted(str(Requirement(item))
                       for item in importlib.metadata.requires("pymarlzooplus") or [])
    assert installed == expected, (installed, expected)
    # A compatible preinstalled CPU wheel can hide an unbounded package requirement.
    # Check the distribution metadata as well as importing Pyro in this environment.
    (torch_requirement,) = (
        Requirement(item) for item in installed if Requirement(item).name == "torch"
    )
    assert torch_requirement.specifier.contains(torch.__version__), torch_requirement
    assert not torch_requirement.specifier.contains("2.16.0"), torch_requirement
    setuptools_requirements = [
        Requirement(item) for item in installed if Requirement(item).name == "setuptools"
    ]
    assert len(setuptools_requirements) == 1
    assert not setuptools_requirements[0].specifier.contains("81")
    assert Version(importlib.metadata.version("setuptools")) < Version("81")
    # Every Python in the installation matrix needs the same run isolation contract.
    (wandb_requirement,) = (
        Requirement(item) for item in installed if Requirement(item).name == "wandb"
    )
    assert wandb_requirement.marker is None, wandb_requirement
    assert not wandb_requirement.specifier.contains("0.19.10"), wandb_requirement
    wandb_version = Version(importlib.metadata.version("wandb"))
    assert wandb_version > Version("0.19.10"), wandb_version
    assert wandb_version in wandb_requirement.specifier, wandb_requirement
    opencv_names = {
        "opencv-python",
        "opencv-python-headless",
        "opencv-contrib-python",
        "opencv-contrib-python-headless",
    }
    opencv = sorted(distribution.metadata["Name"].lower().replace("_", "-")
                    for distribution in importlib.metadata.distributions()
                    if distribution.metadata["Name"].lower().replace("_", "-") in opencv_names)
    assert opencv == ["opencv-python-headless"], opencv
    assert re.search(r"GUI:\s+NONE", cv2.getBuildInformation()), cv2.getBuildInformation()
    return {
        "python": sys.version,
        "package_origin": str(origin),
        "display_independent_metadata": True,
        "opencv_distributions": opencv,
        "setuptools": importlib.metadata.version("setuptools"),
        "wandb": str(wandb_version),
        "opencv": cv2.__version__,
        "numpy": importlib.metadata.version("numpy"),
        "torch": torch.__version__,
        "pyro-ppl": pyro.__version__,
        "sacred": importlib.metadata.version("sacred"),
    }


def run_sacred_experiment(output: Path) -> Dict[str, object]:
    """Run Sacred from the installed package with a real persisted observer.

    Args:
        output: Artifact directory for the experiment's JSON records and logs.

    Returns:
        Dict[str, object]: Actual result and metrics checked after successful completion.
    """
    from pymarlzooplus.utils.runtime.sacred_utils import prepare_sacred_import

    prepare_sacred_import()
    from sacred import Experiment
    from sacred.observers import FileStorageObserver
    from sacred.run import Run

    experiment = Experiment("installed_package", save_git_info=False)
    experiment.add_config({"value": 21})
    observer_root = output / "sacred"
    experiment.observers.append(FileStorageObserver.create(str(observer_root)))

    @experiment.main
    def measured_result(value: int, _run: Run) -> int:
        """Exercise Sacred configuration injection and persisted scalar metrics.

        Args:
            value: Integer supplied by a real configuration override.
            _run: Active Sacred run owning the metrics and experiment result.

        Returns:
            int: Twice the configured value, also written as a scalar metric.
        """
        result = 2 * value
        _run.log_scalar("measured_result", result, 0)
        return result

    run = experiment.run(config_updates={"value": 23})
    assert run.status == "COMPLETED", run.status
    assert run.result == 46, run.result
    metrics = json.loads((observer_root / str(run._id) / "metrics.json").read_text())
    assert metrics["measured_result"]["values"] == [46], metrics
    return {"status": run.status, "result": run.result, "metrics_persisted": True}


def main() -> None:
    """Check a fresh virtual environment from outside the source checkout.

    Returns:
        None: Writes installation evidence; any assertion makes CI fail.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--without-display", type=Path, required=True)
    parser.add_argument("--with-display", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = verify_installation(args.without_display, args.with_display, args.source)
    report["experiment"] = run_sacred_experiment(args.output)
    (args.output / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
