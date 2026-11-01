# Single-boundary rod branches

The Y-junction source has 60 rigid segments and 59 rod relations. Its fixed body is segment 19, at a branch end rather than the authored directed root. Basis integration must reach every movable segment without moving the fixed boundary.

Keep authored material frames, rest bend/twist, residuals, Jacobian pullbacks and graph relations unchanged. Build an undirected adjacency view of the forest and choose the sole prescribed body as the integration root. On a reversed edge, exchange the parent/child Jacobian blocks for basis construction only. The same batched 6x6 solve and affine parallel prefix then propagate six material fields through all branches. The complete response still has at most 12 protected columns per connected interaction component and no global dynamics solve.

Components with no prescribed body retain the original root and operation order. Reject cycles and components with multiple prescribed bodies until their explicit multi-boundary basis exists. Non-rod free bodies keep the rigid tokenizer. No additional neural parameters or VBD prediction calls are introduced.

Data qualification now accepts stationary zero-mass bodies only when every recorded input/output pose exactly equals the source pose and every velocity is zero. Retain accepted-state and past-dual continuity checks, fresh collision queries, zero-Dahl memory preparation and source final checks. Moving prescribed bodies, nonzero-Dahl import and retained collision caches remain separate contracts.

The authored Y scene is suspended and its complete source episode has no ground-contact candidates. Its selected training samples must exercise the actual branch, reversed integration, fixed boundary and nonzero material forces, with a real shared-head gradient. Existing initial-rest-pose samples retain their loaded-contact requirement. Data qualification alone adds no trained demo.

Acceptance follows the user's task-level criterion: broadly comparable motion and key behavior. Do not gate on identical trajectories. Check finite motion, the fixed endpoint, connected material anchors, bounded stretch and the source task; record shape and trajectory differences separately. Complete quality and physical realtime remain independent of optimizer coverage.
