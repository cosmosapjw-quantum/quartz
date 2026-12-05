# Independent bounded cleanup gate review

Reviewed `native_agent/consolidation156/consolidate156.py` SHA256
`e9d715d45e66b090b6ef78b7894d81975ad3de2d55978667278e255494f01680`.
Scope: the final `validate_gates` changes addressing two previously reported
concrete gaps. This was a local source review; no native test suite was rerun,
no remote files were inspected, and no archive or deletion was executed.

1. The original operational closure is now a hard requirement, independently
   of caller-provided `require` fields. Its exact schema/status, 20 publication
   and drift stages, R01–R10/C01–C10 order, three Git closure flags, and the
   actual `restored.native_status`/`restored.external_status` fields match
   `close_operations156.py` and require successful completion. CI colour is
   preserved as evidence rather than strengthened into a new condition.
2. Every required file in the portable runtime retention manifest is now
   rehashed with its recorded size and mode and linked to an independently
   restored archive member. Repository files additionally permit a restored
   Git bundle proof at the exact runtime HEAD and path, with blob bytes and
   tree mode checked. Data files have no Git fallback. The retention manifest
   is bound to the runtime summary's repository HEAD and runner source SHA.

Both reported blockers are resolved within this scope. No additional concrete
blocker was found in this bounded diff. The sibling's focused test receipts
remain separate evidence; this review does not claim those tests were rerun or
that the actual consolidated archive, 46-model runtime, or cleanup has run.
