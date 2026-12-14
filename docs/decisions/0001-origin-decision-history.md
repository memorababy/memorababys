# Decision 0001: append-only origin independence decisions

The origin's current independence status is not stored as a mutable property. Each caller assertion is an append-only row in `origin_decisions`, including the status, decision maker, basis and timestamp. The latest decision is exposed through `current_origin_independence`.

This supports later corrections without erasing history. MEMORA records the caller's assertion; it does not verify whether origins are genuinely independent.
