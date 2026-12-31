# CommonsenseQA during late VelRes-Sum training

This read-only analysis follows the [Sum run](2026-12-31-velres-simple-g16-alpha-sum.md)
at frozen revision `4ebee99e86bcb7fe80a04e68f2d371bef2ebc9bb`. It uses existing weights.
There are no updates to the training schedule, checkpoint retention or official CORE history.

## Protocol

The source run uses eight H100s, seed 42, BF16, FA3 and context 2,048.
A separate evaluator reads each completed checkpoint on eight ranks.
The CORE bundle contains 1,221 four-choice items. Use the existing tokenizer,
shuffled order and ten examples per item. The correct label counts in A/B/C/D order
are 239, 255, 492 and 235. A uniform random guess has 25% accuracy. The published
CORE aggregation retains its configured 20% centering constant for this task.
All accuracies below are raw or explicitly balanced, before CORE centering.

- Original letter accuracy scores the four next-token labels after the question and choices.
  Balanced accuracy is the unweighted average of the four recalls.
- A/C AUROC uses gold A or C (731 items), C positive, with score log p(C) − log p(A).
  Tied comparisons receive half credit. Also record the mean across all six letter pairs.
- Rotation accuracy averages the four cyclic positions of the answer on each question.
  Rotate the test item's choice texts and correct index together, keeping demonstrations fixed.
- Text accuracy drops the choice list and scores answer text continuations, using the
  same demonstration IDs with full answer texts. The primary result uses mean token log
  probability. Also track summed log probability. The two formats differ in the prompts.

## Initial observations

| Step | Original | Balanced | A/C AUROC | Rotations | Text |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40,000 | 23.51% | 26.90% | 0.535 | 27.05% | 64.78% |
| 41,000 | 31.45% | 35.29% | 0.700 | 34.85% | 64.46% |
| 41,500 | 44.47% | 41.05% | 0.735 | 41.81% | 64.29% |
| 42,000 | 33.33% | 38.15% | 0.733 | 39.11% | 64.78% |
| 42,500 | 30.79% | 33.77% | 0.616 | 34.77% | 64.70% |

The original-position scores reproduced the original scorer for all five available
checkpoints in this interval. Step 40,500 had already rotated out of retention.
At 42,500 the A/C ranking and the position-balanced tests both declined, while
answer-text discrimination changed little. A common additive shift of all A/C
margins alone would leave their AUROC unchanged.

## Remaining measurements

The evaluator is queued for 43,000 through 46,500 every 500 updates and the final
46,875 checkpoint. Save per-item scores and a separate cumulative table. Compare
the last original-position measurement with the final scheduled CORE evaluation.
The diagnostics run on the same hardware as training and can reduce throughput
temporarily. Treat timing during these intervals accordingly.
