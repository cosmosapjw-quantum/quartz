#!/usr/bin/env python3
"""Origin164 R03 probe: analytical memory-ceiling model and rollback audit of src/mcts/{tt.rs,tie162.rs}.

Verifies NEXT164 §2.3 default-on readiness gaps:
  1) Uncapped cross-TypeId thread-local bucket retention (NUM_BUCKETS * (16 KiB + 512 KiB) per TypeId);
  2) Missing QUARTZ163_TT_REUSE=0 explicit rollback override when QUARTZ163_V4=1 in tie162.rs.
Writes RUN/probe164/TT_LIFECYCLE_MODEL164.json.
"""

import re
import time
from pathlib import Path
import engine164 as E


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    tt_src = (E.ROOT / "src/mcts/tt.rs").read_text()
    tie_src = (E.ROOT / "src/mcts/tie162.rs").read_text()

    num_buckets = 256
    slots_per_bucket = 1024
    bytes_per_slot = 16
    init_arena_bytes = 64 * 1024
    max_recycled_arena = 512 * 1024
    assert "pub const NUM_BUCKETS: usize = 256;" in tt_src
    assert "const MAX_RECYCLED_ARENA_BYTES: usize = 512 * 1024;" in tt_src

    m = re.search(
        r"pub\(crate\)\s+fn\s+tt_reuse163\(\)\s*->\s*bool\s*\{([^}]+)\}", tie_src, re.S
    )
    assert m is not None
    body = m.group(1)
    # Check whether QUARTZ163_TT_REUSE="0" is explicitly handled before `|| v4_163()`
    handles_explicit_zero = 'Ok("0")' in body or 'Some("0")' in body
    per_bucket_init = slots_per_bucket * bytes_per_slot + init_arena_bytes
    per_bucket_max = slots_per_bucket * bytes_per_slot + max_recycled_arena
    single_tt_init_mib = (num_buckets * per_bucket_init) / (1024 * 1024)
    single_type_max_mib = (num_buckets * per_bucket_max) / (1024 * 1024)
    k_types = 6  # chess, connect4, go, gomoku/gomoku15, hex, tictactoe move TypeIds
    cap_mib = 32.0
    scaling = {}
    for threads in (1, 4, 12, 24):
        scaling[f"T{threads}"] = dict(
            uncapped_worst_mib=round(threads * k_types * single_type_max_mib, 2),
            capped_32mib_max_mib=round(threads * cap_mib, 2),
            reduction_factor=round(
                (threads * k_types * single_type_max_mib) / (threads * cap_mib), 2
            ),
        )
    res = dict(
        schema="origin164_tt_lifecycle_model/v1",
        tt_rs_sha256=E.sha(E.ROOT / "src/mcts/tt.rs"),
        tie162_rs_sha256=E.sha(E.ROOT / "src/mcts/tie162.rs"),
        parent_handles_explicit_zero_rollback=handles_explicit_zero,
        num_buckets=num_buckets,
        per_bucket_init_bytes=per_bucket_init,
        per_bucket_max_bytes=per_bucket_max,
        single_tt_active_init_mib=single_tt_init_mib,
        single_type_worst_mib=single_type_max_mib,
        distinct_move_type_families=k_types,
        proposed_per_thread_cap_mib=cap_mib,
        covers_full_active_single_tt=bool(cap_mib >= single_tt_init_mib),
        multi_thread_scaling=scaling,
        allin_cpu_ns=int((time.process_time() - c0) * 1e9),
        wall_s=time.perf_counter() - t0,
        producer_sha256=E.sha(__file__),
    )
    E.write(E.RUN / "probe164" / "TT_LIFECYCLE_MODEL164.json", res)
    print(
        "TT_LIFECYCLE164_OK",
        f"zero_override={handles_explicit_zero}",
        f"active_tt={single_tt_init_mib:.1f}MiB",
        f"T24_uncapped={scaling['T24']['uncapped_worst_mib']}MiB -> {scaling['T24']['capped_32mib_max_mib']}MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
