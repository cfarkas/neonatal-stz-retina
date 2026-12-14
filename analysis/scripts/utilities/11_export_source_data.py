#!/usr/bin/env python3
"""Export the source data of every figure as one workbook per figure.

Each figure's stages write their tables to <FigN>/source_data/*.csv; this
gathers them, unchanged, into supplementary_tables/Source_Data_<figure>.xlsx,
one sheet per table, with an index sheet naming the CSV each sheet comes from.
The CSVs stay the machine-readable artefact; the workbook is what a reader
opens next to the figure.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
import paper_common as pc  # noqa: E402

TABLES = pc.PAPER_ROOT / "supplementary_tables"
#: Figure folder and the name the workbook carries.
FIGURES = {
    "Fig1": "Source_Data_Figure_1",
    "Fig2": "Source_Data_Figure_2",
    "FigS1": "Source_Data_Supplementary_Figure_1",
}
EXCEL_MAX_ROWS = 1_048_575


def sheet_name(stem: str, used: set[str]) -> str:
    """The table's name without its figure prefix, within Excel's 31 characters."""
    name = re.sub(r"^Figure_S?\d+_", "", stem)[:31] or stem[:31]
    base, k = name, 2
    while name.lower() in used:
        suffix = f"_{k}"
        name, k = base[: 31 - len(suffix)] + suffix, k + 1
    used.add(name.lower())
    return name


def main() -> int:
    pc.ensure(TABLES)
    written, inputs = [], {}
    for figure, stem in FIGURES.items():
        csvs = sorted((pc.figure_dir(figure) / "source_data").glob("*.csv"))
        if not csvs:
            continue
        out = TABLES / f"{stem}.xlsx"
        used: set[str] = {"index"}
        index = []
        with pd.ExcelWriter(out, engine="openpyxl") as book:
            frames = []
            for path in csvs:
                frame = pd.read_csv(path, low_memory=False)
                if len(frame) > EXCEL_MAX_ROWS:
                    raise RuntimeError(f"{path.name} has more rows than a sheet holds")
                name = sheet_name(path.stem, used)
                frames.append((name, frame))
                index.append(
                    {
                        "sheet": name,
                        "source_csv": str(path.relative_to(pc.PAPER_ROOT)),
                        "rows": len(frame),
                        "columns": frame.shape[1],
                        "sha256": pc.sha256_file(path),
                    }
                )
                inputs[str(path.relative_to(pc.PAPER_ROOT))] = index[-1]["sha256"]
            pd.DataFrame(index).to_excel(book, sheet_name="index", index=False)
            for name, frame in frames:
                frame.to_excel(book, sheet_name=name, index=False)
        written.append(out)
        print(f"{out.name}: {len(csvs)} tables")
    pc.write_receipt("supplementary_tables", __file__, inputs=inputs, outputs=written)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
