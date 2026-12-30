"""Windowed executable entry point. File operations need no network connection."""

import multiprocessing
import os
import sys

if __name__ == "__main__":
    multiprocessing.freeze_support()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    if len(sys.argv) > 1:
        from goodcover.cli import main
    else:
        from goodcover.gui import main
    raise SystemExit(main())
