#!/usr/bin/env python3
"""Move a drafted Origin166 stage artifact into the research directory, register candidate, checkpoint."""

import json
import shutil
import sys

import common166 as C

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
    candidates = C.read(C.D / "CANDIDATES166.json")
    if stage not in candidates:
        candidates[stage] = table[stage]
        C.write(C.D / "CANDIDATES166.json", candidates)
    return C.checkpoint(stage, note)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
