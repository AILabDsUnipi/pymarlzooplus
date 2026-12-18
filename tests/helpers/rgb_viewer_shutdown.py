from __future__ import annotations

import atexit
import json
import sys
from typing import List

import numpy as np

from pymarlzooplus.utils.media.rendering_utils import RGBFrameViewer


def main(mode: str) -> None:
    """Check real native resource lifetimes through a child interpreter's shutdown.

    Args:
        mode: Explicit cleanup, simulated interruption, or atexit-owned cleanup.

    Returns:
        None: Prints a report only after the viewer shutdown callbacks have run.
    """
    viewers: List[RGBFrameViewer] = []

    def verify_closed() -> None:
        """Validate state after later-registered native cleanup callbacks complete.

        Returns:
            None: Emits the machine-readable close count; failures appear on stderr.
        """
        assert all(viewer.window is None and not viewer.isopen for viewer in viewers)
        print("RGB_VIEWERS_CLOSED " + json.dumps({"mode": mode, "closed": len(viewers)}))

    atexit.register(verify_closed)
    try:
        for index in range(2):
            viewer = RGBFrameViewer("Shutdown {}".format(index))
            viewers.append(viewer)
            viewer.show(np.full((30, 40, 3), 64 + index, dtype=np.uint8))
        if mode == "interrupted":
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    finally:
        if mode != "abandoned":
            for viewer in viewers:
                viewer.close()


if __name__ == "__main__":
    main(sys.argv[1])
