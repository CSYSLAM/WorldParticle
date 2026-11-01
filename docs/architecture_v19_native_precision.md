# Accepted state precision and native projection

The direct training loop carries the accepted float64 State to the next prediction. The native rod adapter previously exported float32 poses and re-read them for dynamics, while material history retained the accepted float64 poses. Those two representations need not coincide even when the caller changes nothing.

On twenty actual Y steps, the maximum COM discrepancy is about 6.55e-8 m and angular strain discrepancy 1.33e-7 rad. At the authored stiffness/damping and timestep, this discrepancy can contribute about 1.13 N to a linear elastic channel and 0.160 Nm to an angular damping channel. These are local constitutive contributions, not complete net dynamic residuals or proof of the complete Y failure cause.

The opt-in `rod_native_float64_state` bridge preserves the accepted state when a supplied native pose/velocity exactly equals its float32 projection. A changed native pose or velocity is read as the new input. The first state is read from native buffers. Rendering and the source controller still use the original native arrays; no teacher trajectory or VBD dynamics participates.

Accepted positions/orientations already exist in `rod_previous_x/q`. Two restartable runtime fields, `rod_native_v` and `rod_native_omega`, retain the accepted velocities. The native snapshot therefore contains nine fields; the seven physical/material history fields alone are passed to the model. Missing or invalid runtime fields reject before querying geometry. Rejection commits no cache or material history. Complete restart must restore both velocity fields as well as the existing history.

CPU/CUDA probes verify first commanded motion, nonzero COM, Dahl once-per-step commit, 4+4 restart, rejected first motion, changed native velocity recognition and missing-cache rejection. A twenty-step precision probe removes the extra strain/damping discrepancy. Complete native Y behavior and comparison with the original/converged references remain separate tests. The bridge adds no neural parameters, nonlinear rounds or line-search scales. Existing checkpoints omit the flag and keep the old native I/O behavior.

New runner artifacts also retain the final accepted float64 pose, and exact accepted velocity when the bridge is enabled. This permits meaningful high-stiffness residual diagnostics without relying only on the rendered float32 projection.
