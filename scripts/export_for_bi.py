"""Write tidy CSVs for Tableau / Power BI into exports/, and memos into memos/.

Runs the readout for every dataset whose raw file is present. Each table
is one CSV with a `dataset` column, so all datasets share one dashboard.
Also runs the ASOS peeking replay (scripts/replay_asos.py) if ASOS is present.
"""

from pathlib import Path

import pandas as pd
import replay_asos  # same folder as this script

from readout.loaders import LOADERS, available_datasets
from readout.memo import render_memo
from readout.pipeline import run_readout
from readout.tables import readout_tables

ROOT = Path(__file__).resolve().parents[1]
EXPORT_DIR = ROOT / "exports"
MEMO_DIR = ROOT / "memos"


def main() -> None:
    names = available_datasets()
    if not names:
        print("No datasets downloaded. Run: uv run python scripts/download_data.py")
        return

    collected: dict[str, list[pd.DataFrame]] = {}
    for name in names:
        readout = run_readout(LOADERS[name].load())
        (MEMO_DIR / f"{name}.md").write_text(render_memo(readout), encoding="utf-8")
        for table, df in readout_tables(readout).items():
            collected.setdefault(table, []).append(df)
        print(f"{name}: readout done, memo written to memos/{name}.md")

    EXPORT_DIR.mkdir(exist_ok=True)
    for table, frames in collected.items():
        path = EXPORT_DIR / f"{table}.csv"
        pd.concat(frames, ignore_index=True).to_csv(path, index=False)
        print(f"exports/{table}.csv")

    replay_asos.main()


if __name__ == "__main__":
    main()
