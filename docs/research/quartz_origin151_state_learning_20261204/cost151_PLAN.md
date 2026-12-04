# Cost151: complete-pipeline controller experiment

Frozen baseline_PUCT versus full_meta23_transfer, same Origin150 B/1507 native model and cap16. This is a new native transfer, not historical NN7 A1/C3LI byte identity.

- 23 lanes, four archived calibration roots, three timing repetitions, two arms:552 searches.
- Four newly generated heldout histories per lane, three timing repetitions, baseline/candidate/frozen route:828 searches.
- One heldout opening per lane, both routed-player colors:46 games, max60 seconds and120 plies (225 for15x15 Gomoku).
- Freeze all heldout histories before search; exclude exact archived x256 and transcript overlap, without claiming iid or full symmetry-orbit novelty.
- Route per lane/model SHA: all planned calibration decisions agree, no extra NN calls, every-root median complete CPU nonincrease, and overall median saving exceeds5% plus measured lookup debit. Otherwise baseline. This is a heuristic, not a conditional confidence bound.
- Linux target-process CPU clock plus wrapper process CPU are the complete measured CPU. Handler/search/model clocks are subsets. Wall time remains separate. Child rusage reconciles startup/shutdown and unallocated overhead.
- Routing and model identity freeze before heldout; no route transfer to new151 model weights. All timeouts, failures, censored games, zero-effect routes and decisions are retained.
