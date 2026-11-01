# Retain accepted primal iterates within a fixed budget

The 17-scene trial stopped before its 46th optimizer update on the second predicted step of mixed-bag window 155. Parent26 and the rejected 45-update weights independently reproduce the same pattern: all 2047 entities have a selected point in the first three regular rounds; in round four, 1966 moving entities have no selected proposal. Inverse, response and contact validity remain true. The old rule rejects the complete physical step and returns its input despite those earlier accepted points.

The opt-in `retain_accepted_primal_iterate` policy keeps the last selected point when a later internal proposal fails. Each entity must have a selected regular iterate or meet the unchanged numerical-root condition. The warm predictor alone does not satisfy this requirement. An entirely stalled non-root step still rejects. This is a finite-budget approximation, not a convergence claim.

All predictor/domain checks, motion budgets, material validity, inverse/response validity, candidate merit tests, finite-state checks and final geometry checks remain in force. Four rounds and the same five line-search scales run; there are no extra dynamics calls, hidden retries or VBD fallback. Numerical duals retain their existing bounded four updates. Physical history commits once at the accepted end of the physical step, or remains unchanged on rejection.

The failed 45-update trial remains separate and grants no selected optimizer ancestry. The retry starts again from parent26 with the same seed, dataset order, learning rate and regression caps. Require its first 45 NN updates to match the failed prefix bitexact, then revisit the exact rejected mixed sample. Record how many entities retain earlier points. Old checkpoints omit the flag and keep the original rule.

Verification must exercise actual retention, confirm output equals the previously selected point for retained entities, obtain a finite nonzero two-step head gradient, reject a deliberately stalled non-root step and reject invalid motion. Native full-task behavior remains a separate requirement; this policy does not certify accuracy merely because a point is feasible.
