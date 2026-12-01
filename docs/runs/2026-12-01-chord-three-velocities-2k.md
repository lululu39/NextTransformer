# Three tangent velocities from rest

Compare one position and three tangent velocities with the completed six-control [single-velocity reference](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5). Each site learns one lookahead, two position gains, three routing scores and one independent retention and pair of velocity-write gains per stream. Routing scores start uniform. The three retentions start at 0.2, 0.5 and 0.9. Every velocity write gain starts at 0.5. The final MLP omits velocity writes.

The protocol retains seed 42, native zero branch initialization, input smear, 12 attention VE sites, 23 blocks of width 1536 with FFN 6144, sequence length 2048, BF16 states, native auxiliary LR, and the original 46,875-update ClimbMix schedule. The bounded research segment covers 2,000 updates. Sample all three pairwise velocity cosines on nonzero incoming states, the average routing weights, native BPB and throughput. The previous lookahead-anchor run was stopped at the owner's request and has a complete recovery checkpoint at 15,500.

[Method and reference](../../nexttransformer/methods/chordres_three_velocity/) · [GPU oracle](../../tests/test_chordres_three_velocity.py) · [Eight-GPU comparison config](../../configs/residual/chordres_three_velocity.json)
