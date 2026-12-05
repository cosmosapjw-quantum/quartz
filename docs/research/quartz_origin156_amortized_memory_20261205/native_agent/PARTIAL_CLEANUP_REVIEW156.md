# Sole interrupted partial cleanup: bounded review

**Reviewed correction accepted within scope; no remaining concrete blocker found.** Actual cleanup was not executed by this reviewer and remains gated on the actual final external C10 restore.

Initial reviewed source: `5bb8cbb18ac008ffb1bf0fd339d63e060b8343a3b01f1062b170badf88261928`. Corrected source: `4431b5f116b2f8d61d72fc3dcf07fd88c6a682da5d01a49def87bc0012bacad7`.

The helper targets only the single root-owned quarantined `objects/dbcdf32735aa9979beeee5a881dbcda8ca7c74635ea2ee2b01e69518df196811.partial` (3,242,596 bytes) identified by the verified actual bulk receipt. It requires successful bulk dispatch, exact helper source identity, full external C10 readback, remote HEAD, the canonical CAS object with the exact same full SHA and size, unchanged target stat, and quiescence. The target parent must be its resolved real directory; its captured device/inode must equal both the open no-follow directory descriptor and the current directory at the sole basename unlink. It does not delete the canonical CAS or any directory.

The initial source had an actual failure-recording gap: an exception after successful unlink but before AFTER completion could leave no explicit local failure receipt recording the removed path. Root corrected the source by appending the removed path immediately after unlink, wrapping BEFORE-through-AFTER in the failure handler, and writing a synchronized local FAILURE receipt with removed paths, observed target existence, the BEFORE reference and the error before rethrowing. Root also added the required post-probe restored-file count equality to the C10 readback guard. The pinned A/H/C sources are unchanged.

Two narrow temporary-file fixtures exercised the exact corrected source AST for that BEFORE-through-AFTER block: (1) an injected parent-directory fsync failure after the real unlink; (2) an injected external AFTER receipt copy failure. Both produced `failed_after_delete`, the exact removed path and `target_path_exists=false`, preserved identical local/external BEFORE bytes, retained the canonical bytes and stat, and propagated the error. The second fixture also preserved its durable local AFTER receipt. Both passed in one local invocation.

`check_partial_cleanup_failure156.py` and `PARTIAL_CLEANUP_FAILURE_CHECKS156.json` preserve the source pin, exact AST identity and observations. These fixtures deliberately did not repeat full C10/ownership/digest preflight or simulate independent mounts, host failure or production storage. They validate the two identified exception paths, not every possible process or device failure.

No remote calls, production deletion or root source edits were performed by this review. Source corrections were made by root; publication and actual cleanup completion require their own receipts.
