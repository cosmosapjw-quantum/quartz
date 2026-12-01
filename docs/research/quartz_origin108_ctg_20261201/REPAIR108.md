R05 initial publication preflight found trailing whitespace; trimmed document before ledger mutation. No scientific change.

C05: inherited generic terminal_status requires end-of-game/horizon input. Initial Go smoke stopped before any evaluator query; adapter now handles active states before calling it. Rapfi smoke had passed and is retained. Wall timer simplified to monotonic elapsed.

C06: generic request metadata stored a shared mutable h list; confirmed raw tail request.h equals final path while row.history has exact current prefix. Actual query constructs/sends its request before append; all other request fields and native result replay checked. Preserve frozen dev source/raw, reconstruct only h in audit with exact prefix and final-list checks. Arena uses byte-versioned runtime108_fixed.py with h.copy() for stored metadata, no scientific/algorithm change.
