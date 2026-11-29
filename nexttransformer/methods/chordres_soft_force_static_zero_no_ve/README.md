# Static six-control tangent Chord from rest without attention VE

This ablation removes the 12 attention value tables and their gates from the [VE-on static parent](../chordres_soft_force_static_zero/README.md). It inherits fixed zero initial velocity, tangent projection, soft force, six static controls, learned smear and the parent's optimizer groups. The paired launcher initializes retained tensors from the seeded VE-on parent.
