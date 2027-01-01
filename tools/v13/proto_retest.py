"""Charge the last GPU callback to its own request before closing the meter."""

import gc
import sys
from threading import Condition
from unittest.mock import patch
from . import proto_live as run, proto_live_audit as audit
from .dev_replay import require


class Barrier:
    def __init__(self):
        self.event = Condition()

    def wait(self, ready, limit):
        with self.event:
            if not self.event.wait_for(ready, limit):
                raise TimeoutError("incomplete recorded GPU call")


class JoinedMeter(run.s.Meter):
    def __init__(self, *args):
        self.barrier = Barrier()
        super().__init__(*args)

    def run_rows(self, *args, **kw):
        with self.barrier.event:
            try:
                return super().run_rows(*args, **kw)
            finally:
                self.barrier.event.notify_all()


def joined(session, side, req):
    srv, gs = (
        (session.rc_srv, session.rc_gs)
        if side == 0
        else (session.ref_srv, session.ref_gs)
    )
    session._reset_game(srv)
    gs.worker.start(run.s.gpu.NATIVE)
    pos, e = len(gs.batch_sizes), gs.expired_skips
    got = srv.send(req, timeout_ms=12000)
    q = got["response"]
    require(
        "error" not in q and "chosen_idx" in q, "engine response " + str(q.get("error"))
    )
    # A deadline can return before the last queued work reaches the meter.
    # Include dropped batches when dispatch was started. Never fabricate rows.
    expected = q["gpu_blocks"]

    def ready():
        return len(gs.worker.active["requests"]) + gs.expired_skips - e >= expected

    gs.worker.barrier.wait(ready, 2.0)
    with gs.worker.barrier.event:
        rec = gs.worker.finish(gs.batch_sizes[pos:])
    return dict(response=q, rtt_ns=got["rtt_ns"], work=rec, skips=gs.expired_skips - e)


def main():
    dest = run.DEST.parent / "retest"
    gate = run.DEST.parent / "speed/proto_gate"
    with patch.object(run, "DEST", dest), patch.object(run, "ENGINE", gate):
        if sys.argv[1] == "audit":
            audit.main()
            return
        require(sys.argv[1] == "measure", "mode")
        # All arms share the same collector and explicit collection between models.
        gc.disable()
        try:
            with (
                patch.object(run.s, "Meter", JoinedMeter),
                patch.object(run.s.gpu, "one", joined),
            ):
                run.main()
        finally:
            gc.enable()


if __name__ == "__main__":
    main()
