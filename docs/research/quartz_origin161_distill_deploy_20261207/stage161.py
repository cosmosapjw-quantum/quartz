#!/usr/bin/env python3
"""Move a drafted stage artifact into the research directory, register its candidate, checkpoint.

usage: stage161.py STAGE "note"
Drafts live in RUN/pending_stage_drafts (excluded from raw snapshots until moved):
  STAGE.md (or already in place), STAGE_CHECK.json (optional), candidates_R.json / candidates_C.json.
"""

import json
import shutil
import sys
from pathlib import Path

import common161 as C

DRAFTS = C.RUN / "pending_stage_drafts"


def main(stage, note):
    for name in (f"{stage}.md", f"{stage}_CHECK.json"):
        source = DRAFTS / name
        if source.exists():
            shutil.move(str(source), str(C.D / name))
    if not (C.D / f"{stage}.md").exists():
        raise FileNotFoundError(stage + ".md")
    table = json.loads(
        (
            DRAFTS / ("candidates_R.json" if stage[0] == "R" else "candidates_C.json")
        ).read_text()
    )
    candidates = C.read(C.D / "CANDIDATES161.json")
    if stage not in candidates:
        candidates[stage] = table[stage]
        C.write(C.D / "CANDIDATES161.json", candidates)
    return C.checkpoint(stage, note)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
