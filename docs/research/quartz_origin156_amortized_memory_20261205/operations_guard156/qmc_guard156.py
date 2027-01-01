#!/usr/bin/env python3
"""One authorized QMC pause; Linux pidfds only. No group signals or re-pause.

Writes only main OPS/qmc_guard156; reads /proc and the one NEW V3 progress file.
An explicit external renew command is required. SIGKILL/power loss cannot run
Python finally; keep this guardian alive and retain its durable intent journal.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import stat
import sys
import time

OPS = Path("/home/cosmosapjw/quantum/research/quartz_origin156_operations_20261205")
BASE = OPS / "qmc_guard156"
SCRIPT = "run_step2_hsc_act_nuisance_and_qmc.py"
FINISH = "FINISH_OPERATIONS_V3_156.json"
FINISH_PHASES = {
    "failed_preserve_all_evidence",
    "ready_for_exact_HEAD_CI_and_final_receipt",
}
STOPPED = {"T", "t"}
DEAD = {"Z", "X", "x"}
LEASE_NS = 600 * 1_000_000_000
MAX_NS = 7200 * 1_000_000_000


def clock():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def boot():
    return Path("/proc/sys/kernel/random/boot_id").read_text().strip()


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def proc(pid, command=False):
    need(type(pid) is int and pid > 1, "only positive, non-init individual PIDs")
    path = Path("/proc") / str(pid)
    try:
        raw = (path / "stat").read_text()
        fields = raw[raw.rfind(")") + 2 :].split()
        row = dict(
            pid=pid,
            ppid=int(fields[1]),
            startticks=int(fields[19]),
            state=fields[0],
            uid=path.stat().st_uid,
        )
        if command:
            data = (path / "cmdline").read_bytes()
            argv = [x.decode(errors="replace") for x in data.split(b"\0") if x]
            row.update(
                cmdline_sha256=hashlib.sha256(data).hexdigest(),
                script_argument=next((x for x in argv if Path(x).name == SCRIPT), None),
            )
            again = proc(pid)
            need(
                again is not None
                and key(again) == key(row)
                and again["ppid"] == row["ppid"],
                "process identity/parentage changed while reading",
            )
            row["state"] = again["state"]
        return row
    except (FileNotFoundError, ProcessLookupError):
        return None


def key(row):
    return row["pid"], row["startticks"]


def same(row, expected, parent=True, command=True):
    return (
        row is not None
        and key(row) == key(expected)
        and row["uid"] == expected["uid"]
        and (not parent or row["ppid"] == expected["ppid"])
        and (not command or row.get("cmdline_sha256") == expected.get("cmdline_sha256"))
    )


def tree(parent_pid, parent_ticks, expected_boot):
    need(boot() == expected_boot, "boot identity changed")
    root = proc(parent_pid, True)
    need(
        root is not None
        and root["startticks"] == parent_ticks
        and root["script_argument"]
        and root["uid"] == os.getuid()
        and root["state"] not in DEAD,
        "parent identity mismatch",
    )
    table = {}
    for path in Path("/proc").iterdir():
        if path.name.isdigit() and int(path.name) > 1:
            try:
                row = proc(int(path.name))
                if row:
                    table[row["pid"]] = row
            except (PermissionError, ProcessLookupError):
                continue
    need(
        parent_pid in table and same(table[parent_pid], root, command=False),
        "parent changed",
    )
    selected = {parent_pid}
    while True:
        children = {pid for pid, row in table.items() if row["ppid"] in selected}
        if children <= selected:
            break
        selected |= children
    need(os.getpid() not in selected, "guardian must not be part of the QMC tree")
    result = []
    for pid in selected:
        row = proc(pid, True)
        if row is None:
            continue
        need(
            same(row, table[pid], command=False) and row["uid"] == root["uid"],
            "descendant identity/UID changed",
        )
        chain, current, visited = [], row, {pid}
        while current["pid"] != parent_pid:
            ancestor = table.get(current["ppid"])
            need(
                ancestor is not None and ancestor["pid"] not in visited,
                "invalid descendant chain",
            )
            chain.append({k: ancestor[k] for k in ("pid", "ppid", "startticks", "uid")})
            visited.add(ancestor["pid"])
            current = ancestor
        need(
            current["startticks"] == parent_ticks,
            "descendant reaches a reused parent PID",
        )
        row["ancestors"] = chain
        result.append(row)
    need(any(row["pid"] == parent_pid for row in result), "parent exited")
    return sorted(result, key=lambda row: (len(row["ancestors"]), row["pid"]))


def real_directory(path):
    need(
        path.is_dir() and not path.is_symlink() and path.resolve() == path,
        "directory must be exact, real, and non-symlinked: " + str(path),
    )
    need(path.stat().st_uid == os.getuid(), "wrong directory owner")


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value, replace=False):
    need(
        path.is_relative_to(BASE), "write outside the fixed main OPS guardian directory"
    )
    real_directory(path.parent)
    raw = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    target = (
        path.with_name(
            path.name + ".tmp-" + str(os.getpid()) + "-" + str(time.time_ns())
        )
        if replace
        else path
    )
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            need(not path.is_symlink(), "refuse replacing a symlink")
            os.replace(target, path)
        fsync_dir(path.parent)
    except BaseException:
        # Keep failed partial evidence; do not delete or retry a failed operation.
        raise
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    need(
        path.is_relative_to(BASE) or path == OPS / FINISH,
        "read outside fixed operational files",
    )
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r") as stream:
        info = os.fstat(stream.fileno())
        need(
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and info.st_size < 8_000_000,
            "invalid control file",
        )
        return json.load(stream)


def session_path(session):
    need(
        re.fullmatch(r"[A-Za-z0-9_-]{1,80}", session) is not None,
        "invalid session name",
    )
    real_directory(OPS)
    return BASE / session


def load_plan(session):
    path = session_path(session)
    real_directory(BASE)
    real_directory(path)
    plan = read_json(path / "PLAN.json")
    need(
        plan["schema"] == "origin156_exact_QMC_pause_plan/v1"
        and plan["session"] == session
        and plan["boot_id"] == boot(),
        "invalid immutable plan",
    )
    digest = hashlib.sha256((path / "PLAN.json").read_bytes()).hexdigest()
    return path, plan, digest


class Release(Exception):
    pass


class Guardian:
    def __init__(self, args):
        need(
            hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"),
            "Linux pidfd APIs required",
        )
        self.path = session_path(args.session)
        BASE.mkdir(mode=0o700, exist_ok=True)
        real_directory(BASE)
        fsync_dir(OPS)
        self.lock = os.open(
            BASE
            / ("parent-" + str(args.parent) + "-" + str(args.startticks) + ".lock"),
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
        )
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        need(
            not os.path.lexists(OPS / FINISH),
            "NEW V3 FINISH must be absent before starting guardian",
        )
        rows = tree(args.parent, args.startticks, args.boot_id)
        self.path.mkdir(mode=0o700, exist_ok=False)
        (self.path / "events").mkdir(mode=0o700)
        fsync_dir(self.path)
        fsync_dir(BASE)
        self.plan = dict(
            schema="origin156_exact_QMC_pause_plan/v1",
            session=args.session,
            helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            boot_id=args.boot_id,
            parent_pid=args.parent,
            parent_startticks=args.startticks,
            script_basename=SCRIPT,
            created_unix_ns=time.time_ns(),
            created_boottime_ns=clock(),
            clock="CLOCK_BOOTTIME",
            lease_stale_seconds=600,
            absolute_limit_seconds=7200,
            guardian=proc(os.getpid(), True),
            initial_processes=rows,
            finish_filename=FINISH,
            finish_session_field="qmc_guard_session",
            finish_phases=sorted(FINISH_PHASES),
            initial_finish_absent=True,
            no_group_signals=True,
            no_automatic_repause=True,
        )
        self.plan_sha = save(self.path / "PLAN.json", self.plan)
        save(self.path / "LEASE.json", self.control("initial_lease"))
        self.admitted = {key(row): row for row in rows}
        self.owned, self.skipped, self.events, self.cancel = {}, set(), 0, None
        self.journal_errors = []

    def control(self, action):
        return dict(
            session=self.plan["session"],
            plan_sha256=self.plan_sha,
            boot_id=self.plan["boot_id"],
            action=action,
            boottime_ns=clock(),
            observed_unix_ns=time.time_ns(),
            writer_pid=os.getpid(),
        )

    def event(self, kind, **fields):
        self.events += 1
        return save(
            self.path / "events" / (f"{self.events:06d}-" + kind + ".json"),
            dict(
                kind=kind,
                boottime_ns=clock(),
                observed_unix_ns=time.time_ns(),
                **fields,
            ),
        )

    def best_event(self, kind, **fields):
        try:
            self.event(kind, **fields)
        except BaseException as error:
            self.journal_errors.append(repr(error))

    def check_release(self):
        if self.cancel:
            raise Release(self.cancel)
        now = clock()
        if now - self.plan["created_boottime_ns"] >= MAX_NS:
            raise Release("absolute_two_hour_limit")
        marker = self.path / "RELEASE.json"
        if marker.exists():
            value = read_json(marker)
            need(
                value["plan_sha256"] == self.plan_sha
                and value["session"] == self.plan["session"],
                "release marker binding mismatch",
            )
            raise Release("explicit_release")
        lease = read_json(self.path / "LEASE.json")
        need(
            lease["plan_sha256"] == self.plan_sha
            and lease["session"] == self.plan["session"]
            and lease["boot_id"] == self.plan["boot_id"]
            and self.plan["created_boottime_ns"] <= lease["boottime_ns"] <= now,
            "invalid lease",
        )
        if now - lease["boottime_ns"] >= LEASE_NS:
            raise Release("lease_stale_600_seconds")
        finish = OPS / FINISH
        if finish.exists():
            value = read_json(finish)
            need(
                value.get("qmc_guard_session") == self.plan["session"]
                and value.get("observed_unix_ns", 0) >= self.plan["created_unix_ns"],
                "new V3 FINISH binding mismatch",
            )
            if value.get("phase") in FINISH_PHASES:
                raise Release("V3_" + value["phase"])

    def verify(self, row):
        current = proc(row["pid"], True)
        if current is None or current["state"] in DEAD:
            return None
        need(same(current, row), "exact target identity/parentage/command changed")
        for ancestor in row["ancestors"]:
            need(
                same(proc(ancestor["pid"]), ancestor, command=False),
                "ancestor identity/parentage changed",
            )
        if row["pid"] == self.plan["parent_pid"]:
            need(
                current["script_argument"] is not None,
                "parent exact script basename changed",
            )
        return current

    def pause_one(self, row):
        self.check_release()
        identity = key(row)
        if identity in self.owned:
            current = self.verify(row)
            need(
                current is None or current["state"] in STOPPED,
                "owned process was continued; never re-pause",
            )
            return
        current = self.verify(row)
        if current is None:
            self.event("exited_before_stop", target=row)
            return
        if row["state"] in STOPPED or current["state"] in STOPPED:
            need(
                current["state"] in STOPPED,
                "initially stopped process was continued externally",
            )
            self.skipped.add(identity)
            self.event(
                "preexisting_stop_untouched", target=row, immediately_observed=current
            )
            return
        fd = os.pidfd_open(row["pid"], 0)
        claimed = False
        try:
            current = self.verify(
                row
            )  # pidfd acquired, identity checked again before any signal.
            if current is None:
                return
            if current["state"] in STOPPED:
                self.skipped.add(identity)
                self.event(
                    "preexisting_stop_untouched",
                    target=row,
                    immediately_observed=current,
                )
                return
            # This immutable intent is file+directory fsynced BEFORE SIGSTOP.
            self.event(
                "sigstop_intent",
                target=row,
                immediately_observed=current,
                signal="SIGSTOP",
                individual_pidfd=True,
            )
            self.check_release()
            current = self.verify(row)
            if current is None:
                return
            if current["state"] in STOPPED:
                self.skipped.add(identity)
                self.event("externally_stopped_after_intent", target=row)
                return
            # Allocate bookkeeping BEFORE the signal. A failed send never owns a pause.
            ticket = [row, fd, False]
            self.owned[identity] = ticket
            claimed = True
            signal.pidfd_send_signal(fd, signal.SIGSTOP, None, 0)
            ticket[2] = True
            self.event("sigstop_sent", target=row)
            deadline = clock() + 5_000_000_000
            while True:
                self.check_release()
                current = proc(row["pid"])
                if (
                    current is None
                    or key(current) != identity
                    or current["state"] in DEAD
                ):
                    break
                if current["state"] in STOPPED:
                    self.event("stopped_observed", target=row, state=current["state"])
                    break
                need(
                    clock() < deadline,
                    "SIGSTOP did not become observable within five seconds",
                )
                time.sleep(0.05)
        finally:
            if not claimed:
                os.close(fd)

    def pause_closure(self):
        root = next(
            row
            for row in self.plan["initial_processes"]
            if row["pid"] == self.plan["parent_pid"]
        )
        self.pause_one(
            root
        )  # Parent before every descendant, including newly discovered descendants.
        stable, previous = 0, None
        deadline = clock() + 30_000_000_000
        while stable < 3:
            self.check_release()
            need(clock() < deadline, "descendant closure did not stabilize")
            rows = tree(
                self.plan["parent_pid"],
                self.plan["parent_startticks"],
                self.plan["boot_id"],
            )
            for row in rows:
                if key(row) not in self.admitted:
                    self.event("immutable_plan_extension", original_process=row)
                    self.admitted[key(row)] = row
                self.pause_one(self.admitted[key(row)])
            after = tree(
                self.plan["parent_pid"],
                self.plan["parent_startticks"],
                self.plan["boot_id"],
            )
            identities = {(row["pid"], row["startticks"], row["ppid"]) for row in after}
            paused = all(row["state"] in STOPPED | DEAD for row in after)
            stable = stable + 1 if identities == previous and paused else 0
            previous = identities
            time.sleep(0.2)
        self.event("closure_stable", targets=after, stability_observations=3)

    def resume_owned(self):
        results = []
        # Descendants before parent; only successfully sent STOP identities are owned.
        for identity, (row, fd, stop_sent) in reversed(list(self.owned.items())):
            result = dict(
                pid=identity[0], startticks=identity[1], original_state=row["state"]
            )
            self.best_event("sigcont_intent", target=row, individual_pidfd=True)
            try:
                current = proc(row["pid"])
                if not stop_sent:
                    result["status"] = "SIGSTOP_not_sent_no_SIGCONT"
                elif (
                    current is None
                    or key(current) != identity
                    or current["state"] in DEAD
                ):
                    result["status"] = "original_identity_exited_no_signal"
                else:
                    need(
                        row["state"] not in STOPPED and current["uid"] == row["uid"],
                        "invalid ownership",
                    )
                    # Also cancels a still-pending SIGSTOP if a task was stuck in D.
                    signal.pidfd_send_signal(fd, signal.SIGCONT, None, 0)
                    deadline = clock() + 5_000_000_000
                    while True:
                        current = proc(row["pid"])
                        if (
                            current is None
                            or key(current) != identity
                            or current["state"] in DEAD
                        ):
                            result["status"] = (
                                "SIGCONT_sent_original_identity_then_exited"
                            )
                            break
                        if current["state"] not in STOPPED:
                            result.update(
                                status="SIGCONT_sent_running_state_observed",
                                state=current["state"],
                            )
                            break
                        need(
                            clock() < deadline,
                            "SIGCONT sent but stopped state persisted five seconds",
                        )
                        time.sleep(0.05)
            except ProcessLookupError:
                result["status"] = "original_identity_exited_no_signal"
            except BaseException as error:
                result.update(
                    status="resume_failed_requires_explicit_operator_action",
                    error=repr(error),
                )
            finally:
                os.close(fd)
            results.append(result)
            self.best_event("resume_result", **result)
        return results

    def run(self):
        old = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        for sig in old:
            signal.signal(
                sig,
                lambda signum, frame: setattr(
                    self, "cancel", signal.Signals(signum).name
                ),
            )
        reason, failure, result = "unclassified_exit", None, None
        try:
            self.pause_closure()
            state = dict(
                status="paused",
                session=self.plan["session"],
                plan_sha256=self.plan_sha,
                guardian_pid=os.getpid(),
                owned=[list(x) for x in self.owned],
                preexisting_stops_untouched=[list(x) for x in self.skipped],
            )
            save(self.path / "PAUSED.json", state)
            print(json.dumps(state), flush=True)
            while True:
                self.check_release()
                for row in tree(
                    self.plan["parent_pid"],
                    self.plan["parent_startticks"],
                    self.plan["boot_id"],
                ):
                    need(
                        key(row) in self.admitted and row["state"] in STOPPED | DEAD,
                        "closed target tree changed; release rather than re-pause",
                    )
                time.sleep(1)
        except Release as error:
            reason = str(error)
        except BaseException as error:
            reason, failure = "guardian_error", repr(error)
        finally:
            resumed = self.resume_owned()
            result = dict(
                schema="origin156_exact_QMC_pause_result/v1",
                session=self.plan["session"],
                plan_sha256=self.plan_sha,
                release_reason=reason,
                failure=failure,
                status="resume_failed"
                if any("failed" in x["status"] for x in resumed)
                else "released",
                resumed=resumed,
                untouched_preexisting_stops=[list(x) for x in self.skipped],
                journal_errors=self.journal_errors,
                elapsed_seconds=(clock() - self.plan["created_boottime_ns"]) / 1e9,
                no_automatic_repause=True,
                scientific_changes=False,
            )
            try:
                save(self.path / "RESULT.json", result)
            finally:
                for sig, handler in old.items():
                    signal.signal(sig, handler)
                os.close(self.lock)
                print(json.dumps(result), flush=True)
        return result


def control(session, action):
    path, plan, digest = load_plan(session)
    need(
        not (path / "RESULT.json").exists(),
        "session already closed; no automatic re-pause",
    )
    current = proc(plan["guardian"]["pid"])
    need(
        current is not None and key(current) == key(plan["guardian"]),
        "guardian not alive; explicit recovery required",
    )
    value = dict(
        session=session,
        plan_sha256=digest,
        boot_id=plan["boot_id"],
        action=action,
        boottime_ns=clock(),
        observed_unix_ns=time.time_ns(),
        writer_pid=os.getpid(),
    )
    name = "LEASE.json" if action == "renew" else "RELEASE.json"
    save(path / name, value, replace=action == "renew")
    print(
        json.dumps(dict(action=action, session=session, path=str(path / name))),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("inspect", "run"):
        item = sub.add_parser(name)
        item.add_argument("--parent", type=int, required=True)
        item.add_argument("--startticks", type=int, required=True)
        item.add_argument("--boot-id", required=True)
        if name == "run":
            item.add_argument("--session", required=True)
            item.add_argument("--execute", action="store_true")
    for name in ("renew", "release"):
        sub.add_parser(name).add_argument("--session", required=True)
    args = parser.parse_args()
    if args.action == "inspect":
        print(
            json.dumps(
                dict(
                    scope="read_only_proc_no_signals",
                    boot_id=boot(),
                    processes=tree(args.parent, args.startticks, args.boot_id),
                ),
                indent=2,
            )
        )
    elif args.action == "run":
        need(
            args.execute,
            "run requires explicit --execute after root confirms the authorized exact scope",
        )
        result = Guardian(args).run()
        return 0 if result["status"] == "released" and result["failure"] is None else 1
    else:
        control(args.session, args.action)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
