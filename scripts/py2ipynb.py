"""Convert a percent-format Python script (cells separated by `# %%`) into a Jupyter notebook.

`# %% [markdown]` starts a markdown cell; its lines are written as `# text` comments.
Usage: python scripts/py2ipynb.py notebooks/src/kaggle_sanity.py notebooks/kaggle_sanity.ipynb
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def convert(src: str) -> dict[str, object]:
    cells: list[dict[str, object]] = []
    kind, lines = "code", []

    def flush() -> None:
        body = "\n".join(lines).strip("\n")
        if not body:
            return
        if kind == "markdown":
            body = "\n".join(
                ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in body.split("\n")
            )
        source = [ln + "\n" for ln in body.split("\n")]
        source[-1] = source[-1].rstrip("\n")
        cell: dict[str, object] = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    for line in src.split("\n"):
        if line.startswith("# %%"):
            flush()
            kind, lines = ("markdown" if "[markdown]" in line else "code"), []
        else:
            lines.append(line)
    flush()
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.write_text(json.dumps(convert(src.read_text()), indent=1) + "\n")
    print(f"wrote {dst}")
