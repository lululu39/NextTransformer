# Six static controls for tangent Chord from rest

The paired dynamic model is Chord with fixed zero initial velocity, update-based soft force and projection onto the new tangent plane. This model retains those equations and the native attention value embeddings. Each consumed site learns a lookahead coefficient, two positive position steps, a velocity retention and two displacement-write gains. They are shared across tokens at each site. The final MLP has three trainable read/position parameters because its output velocity is unused.

The retained static biases have the same parameter names, initial values, activations and native auxiliary AdamW group as in the dynamic model. Removing 419,328 h-dependent projection entries and 137 learned modulation scales leaves 273 trainable control parameters. The scalar Triton read preserves the BF16 boundary, and the soft-force and tangent writes use the paired control's Triton implementation.
