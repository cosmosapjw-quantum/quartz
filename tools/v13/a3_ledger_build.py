"""Stage an isolated serial QUARTZ ledger instrument. Never patch the live binary."""

import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]

PROBE = r"""
thread_local! {
    static A3: std::cell::RefCell<Vec<Value>> = Default::default();
}

pub(crate) fn a3_take() -> Vec<Value> {
    A3.with_borrow_mut(std::mem::take)
}

fn a3_event(v: Value) {
    A3.with_borrow_mut(|events| events.push(v));
}

// Reachable search graph only. BFS assigns stable IDs independent of allocator addresses.
// Hash exact binary floating point payloads, including widened priors and RTT moments.
fn a3_trace<G: GameState>(engine: &MctsEngine<G>, block: u32, pause: bool) {
    use super::node::ArenaRef;
    use std::collections::HashMap;
    let mut frontier = vec![engine.root];
    let mut ids = HashMap::from([(ArenaRef::as_ptr(&engine.root),0usize)]);
    let mut buf = Vec::<u8>::new();
    let mut i = 0;
    while i < frontier.len() {
        let n = frontier[i];
        let r = Ordering::Relaxed;
        let cand = n.candidates.get().map(|c|
            c.iter().map(|(m,p)| (*m,p.to_bits())).collect::<Vec<_>>());
        writeln!(buf,"{:?}",(
            i,n.hash,n.terminal_value.map(f32::to_bits),cand,n.n_total.load(r),
            n.w_total.load(r),n.rtt_n.load(r),n.rtt_w.load(r),n.rtt_m2.load(r)
        )).unwrap();
        for e in n.read_edges() {
            let child = *ids.entry(ArenaRef::as_ptr(&e.child)).or_insert_with(|| {
                frontier.push(e.child);
                frontier.len()-1
            });
            writeln!(buf,"{:?}",(
                child,e.mv,e.p.to_bits(),e.n.load(r),e.w.load(r),e.m2.load(r),
                e.virtual_losses.load(r),e.virtual_value.load(r)
            )).unwrap();
        }
        i += 1;
    }
    let digest = hmac_sha256::Hash::hash(&buf);
    a3_event(json!({"kind":if pause {"block"} else {"end"}, "block":block,
                   "nodes":i, "sha":digest}));
    if pause {
        if let Some(path) = std::env::var_os("A3_PAUSE") {
            let mut ctl = UnixStream::connect(path).unwrap();
            ctl.set_read_timeout(Some(std::time::Duration::from_secs(3))).unwrap();
            ctl.write_all(&block.to_le_bytes()).unwrap();
            ctl.write_all(&digest).unwrap();
            let mut ack = [0;32];
            ctl.read_exact(&mut ack).unwrap();
            assert_eq!(ack,digest);
        }
    }
}
"""


def inject(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"source drift: {old}")
    return source.replace(old, new)


def overlay(stage):
    core = stage / "src/mcts/coevol166.rs"
    front = stage / "src/mcts_server.rs"
    s = core.read_text()
    patches = [
        (
            "let is_prod = is_prod_ctrl174(ctrl_mode);\n    let root_leg_len = root_state.legal_move_count();",
            "a3_take();\n    let is_prod = is_prod_ctrl174(ctrl_mode);\n    let root_leg_len = root_state.legal_move_count();",
        ),
        (
            "let key_encode_ns = t_all.elapsed()",
            """a3_event(json!({"kind":"plan","requested":states.len(),
                         "miss":miss_indices.len()}));
        let key_encode_ns = t_all.elapsed()""",
        ),
        (
            "let t_recv = Instant::now();\n            let wait_recv_ns: u64;",
            """if let NegotiatedFrame173::Qz173 { conn_epoch } = frame_mode {
                a3_event(json!({"kind":"sent","epoch":conn_epoch,"seq":sent_call_seq,
                        "hash":expected_order_hash,"deadline":wire_deadline_mono_ns,
                        "rows":miss_indices.len()}));
            }
            let t_recv = Instant::now();
            let wait_recv_ns: u64;""",
        ),
        (
            "pipe.gpu_calls += 1;",
            """a3_event(json!({"kind":"commit","seq":sent_call_seq}));
            pipe.gpu_calls += 1;""",
        ),
        (
            "if ctrl.blocks_done >= max_wall_blocks {",
            """if vclock.is_some() { a3_trace(&engine, ctrl.blocks_done, true); }
        if ctrl.blocks_done >= max_wall_blocks {""",
        ),
        (
            "let fin = snapshot_root(&engine, root_state);\n    let edges = engine.root.read_edges();\n    let (final_move_id, visit_probs_out)",
            """if vclock.is_some() { a3_trace(&engine, ctrl.blocks_done, false); }
    let fin = snapshot_root(&engine, root_state);\n    let edges = engine.root.read_edges();\n    let (final_move_id, visit_probs_out)""",
        ),
    ]
    for old, new in patches:
        s = inject(s, old, new)
    f = front.read_text()
    anchor = '        "gpu_blocks": out.stats.gpu_blocks,'
    f = inject(f, anchor, anchor + '\n        "a3": crate::mcts::coevol166::a3_take(),')
    core.write_text(s + "\n" + PROBE)
    front.write_text(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("use a fresh build directory")
    subprocess.run(["bash", "src/alpha2/build.sh", out, "stage"], cwd=ROOT, check=True)
    stage = out / "staged"
    overlay(stage)
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--offline", "--bin", "mcts_demo"],
        cwd=stage,
        env=dict(os.environ, CARGO_TARGET_DIR=str(out), CARGO_BUILD_JOBS="2"),
        check=True,
    )


if __name__ == "__main__":
    main()
