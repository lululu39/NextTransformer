# VelRes with one query per two-state read

Compare [the query preset](../../configs/residual/velres_query.json) against [H90](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/352547f3). H90 stopped at the owner's request at step 800. Its latest complete checkpoint is step 500. Start the new model from scratch.

## Read rule

Each of the 46 sublayers and the prediction head has its own learned query. Within a read, both sources use the same query. Let H be the unit-RMS position and V be the velocity divided by sqrt(mean(v²) + 0.05²).

```text
scores = [dot(q, H), dot(q, V) + b]
alpha  = sigmoid(dot(q, V − H) + b)
x      = RMSNorm((1 − alpha) H + alpha V)
```

The branch consumes x. Preserve the original position as the write anchor, so h_next = h + U. Keep the bounded directional gains, G16 retention and unprojected velocity write unchanged. The final prediction head reads the updated h and the last MLP's incoming v. The 90/10 starting coefficients use b = −ln(9).

The query occupies the former gate projection row at each site. As in the native Block AttnRes model, use zero-initialized queries, direct dot products and the auxiliary AdamW group (peak LR 0.000848528137423857, betas 0.9 and 0.95, weight decay 0, epsilon 1e−10). Removing only the 47 gate modulation scales reduces the parameter count to 1,357,200,107. The step and write scales remain at 0.01 initially. The query operates on the normalized values themselves, while the other controls continue to use h alone.

## Implementation and run

The fused read forms one score difference without materializing a stack of sources. The backward propagates both score derivatives through their respective normalizers and reduces the query gradient in tiles. [Tests](../../tests/test_velres_query.py) compare the output and gradients with explicit two-score softmax in double precision. The eight-rank check also exercises variable-length CORE scoring, post-write readout and FSDP gradients. The [cost record](../../evidence/costs/velres-query-20261225/velres_query.json) places the run 0.327% above the anchor.

Keep seed 42, BF16, FA3, 23 layers, width 1,536, FFN width 6,144 and 12 attention value tables. Use the same ClimbMix order, tokenizer and eight ranks with eight accumulation rounds of eight 2,048-token sequences per rank. Use the original 46,875-step Muon and AdamW schedule with 40 warmup updates and all scheduled BPB, CORE-22 and checkpoint events. Check three untracked updates before starting the formal run.
