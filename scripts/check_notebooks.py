"""Report every failing cell of executed notebooks (run with ``nbconvert --allow-errors``).

    python scripts/check_notebooks.py <folder of executed notebooks>

For each cell that raised, prints the notebook, the cell, the error, the failing line and what the cell
printed, so one CI run shows every failure instead of stopping at the first. Exit code 1 if any cell
failed. A later failure in the same notebook can be a consequence of an earlier one.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*m")
ARROW = re.compile(r"^\s*-+>")   # IPython marks the failing line with an arrow


def text(x) -> str:
    return "".join(x) if isinstance(x, list) else (x or "")


def failures(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for n, cell in enumerate(c for c in nb["cells"] if c["cell_type"] == "code"):
        outputs = cell.get("outputs", [])
        errors = [o for o in outputs if o.get("output_type") == "error"]
        if not errors:
            continue
        err = errors[0]
        trace = ANSI.sub("", "\n".join(err.get("traceback", [])))
        failing = [ln.strip() for ln in trace.splitlines() if ARROW.match(ln)]
        printed = "".join(text(o.get("text")) for o in outputs if o.get("name") == "stdout").rstrip()
        report = [f"{path.name}, code cell {n + 1}: {err.get('ename')}: {err.get('evalue')}"]
        if failing:
            report.append("  failing line: " + failing[-1])
        if printed:
            report.append("  printed:\n" + "\n".join("    " + ln for ln in printed.splitlines()))
        out.append("\n".join(report))
    return out


def main(folder: str) -> int:
    found = []
    for path in sorted(Path(folder).glob("*.ipynb")):
        found += failures(path)
    for report in found:
        print(report, end="\n\n")
    print(f"{len(found)} failing cell(s)" if found else "every notebook cell passed")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
