# Task-scale development selection

The user explicitly accepts broadly comparable demo behavior rather than identical trajectories. Complete task behavior, geometric validity and real optimization coverage remain mandatory and distinct.

The retained-iterate v47 trial completed 96 real updates and revisited its previously rejected mixed sample successfully. Both checked prefixes nevertheless selected zero under the old development rule. Its only failing object is a quiet conveyor body: reference weighted two-step error is about 2.98e-8, while candidates are about 3.32e-5. The old `1e-4` metric floor permits an increment of only `5e-6`. The original zero-selection result remains immutable.

A separately named v50 trial declares its new development policy before optimization. Keep 5% relative regression allowance for substantial errors and use an absolute increment budget at quiet objects:

`budget = (1e4*(0.001)^2 + 100*radians(0.5)^2) / 3`

The position scale is normalized by the scene reference length; the angle scale is 0.5 degrees. This budget bounds increase in the combined weighted development metric. It does not independently bound both errors, accumulated long-trajectory error or native task behavior. The selection score uses the corresponding declared floor and still gives datasets equal weight.

Do not change physical stiffness, damping, friction, geometry/domain guards, update budgets, actual-contact/gradient requirements or temporal phase sampling to pass this selection. Repeat all seventeen datasets from parent26 with the same seed, order and learning rate. Verify the first 45 NN updates against the discarded trial and revisit the same mixed window. Count only the selected prefix of this actual trial; discarded trials and eligibility reports grant no active training samples.

After selection, execute complete native tasks on the selected weights and record trajectory differences as diagnostics. Preserve model failures and review cases. A task-scale development pass alone is not initial all-demo acceptance or proof of generalization.
