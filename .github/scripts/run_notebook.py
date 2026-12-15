# SPDX-License-Identifier: Apache-2.0
"""Execute a notebook in its own folder and save it with its outputs; a failing cell fails the job.

    python .github/scripts/run_notebook.py NOTEBOOK OUT
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

src, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
nb = nbformat.read(src, as_version=4)
t0 = time.time()
try:
    NotebookClient(nb, timeout=None, kernel_name="python3",
                   resources={"metadata": {"path": str(src.parent)}}).execute()
finally:
    out.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, out)
    # the printed results of every cell, so the job log shows the scores without the artifact
    for i, cell in enumerate(nb.cells):
        for o in cell.get("outputs", []):
            if o.get("output_type") == "stream" and o.get("name") == "stdout":
                print(f"--- cell {i}\n{o.get('text', '').rstrip()}")
    print(f"{src.name}: {time.time() - t0:.0f} s", flush=True)
