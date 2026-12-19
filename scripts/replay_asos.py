"""Replay the ASOS experiments under naive peeking, GST and mSPRT.

Writes memos/asos.md, exports/asos_replay.csv (one row per series and
confirmation setting) and exports/asos_replay_summary.csv. About a minute.
"""

from pathlib import Path

from readout.loaders.asos import DEFAULT_PATH, load_asos
from readout.memo import render_replay_memo
from readout.sequential import run_replay

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    if not DEFAULT_PATH.exists():
        print("ASOS data not downloaded. Run: uv run python scripts/download_data.py")
        return
    report = run_replay(*load_asos())
    (ROOT / "memos" / "asos.md").write_text(render_replay_memo(report), encoding="utf-8")
    (ROOT / "exports").mkdir(exist_ok=True)
    report.replay.assign(dataset="asos").to_csv(ROOT / "exports" / "asos_replay.csv", index=False)
    report.summary.assign(dataset="asos").to_csv(
        ROOT / "exports" / "asos_replay_summary.csv", index=False
    )
    print(report.summary.to_string(index=False))
    print("memos/asos.md, exports/asos_replay.csv, exports/asos_replay_summary.csv")


if __name__ == "__main__":
    main()
