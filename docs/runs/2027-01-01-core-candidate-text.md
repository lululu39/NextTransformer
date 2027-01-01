# Candidate text evaluation for three CORE tasks

This diagnostic compares final Dense checkpoints after 46,875 updates (49.152B training tokens, seed 42). The table includes the released four-stream SimpleHC. The local two-stream training run is paused at a complete step 24,500 checkpoint and is excluded. The frozen training runs, official CORE scores and training checkpoint files are unchanged.

## Results

Scores are CORE times 100. Task columns show raw accuracy percentages for answer text. The original column uses the published or saved result. The next two columns keep the original letter scores, first with [DCLM v2 centering](https://github.com/mlfoundations/dclm/pull/115) and then with uniform 25% centering for the three tasks. The text column scores answer completions with the same 25% centering. Comparing the last two aggregate columns isolates the effect of changing the prompts and continuations at fixed centering.

| Model | Original | DCLM v2 baselines | Letters 25% | Text 25% | CommonsenseQA | LSAT-AR | Language ID |
|---|---:|---:|---:|---:|---:|---:|---:|
| Delta (MemRes-D) | 35.010 | 32.784 | 33.709 | 35.789 | 67.404 | 25.652 | 32.550 |
| HC | 35.094 | 32.870 | 33.805 | 35.430 | 66.421 | 21.739 | 31.990 |
| mHC | 35.328 | 33.368 | 34.083 | 35.220 | 66.830 | 24.348 | 32.260 |
| Signed VelRes | 35.022 | 32.839 | 33.733 | 35.168 | 64.619 | 20.870 | 31.840 |
| MH-Chord | 35.770 | 33.813 | 34.542 | 35.038 | 66.339 | 20.870 | 31.390 |
| SimpleHC (4 streams) | 35.113 | 33.119 | 33.853 | 35.024 | 66.257 | 21.739 | 32.650 |
| VelRes-Sum | 34.970 | 32.894 | 33.696 | 34.850 | 66.011 | 19.565 | 32.310 |
| ChordRes | 34.838 | 32.831 | 33.590 | 34.569 | 64.292 | 23.043 | 31.850 |
| Dense | 33.095 | 30.576 | 31.756 | 34.253 | 65.192 | 23.913 | 32.800 |
| Flat Chord | 33.807 | 31.771 | 32.552 | 33.879 | 66.257 | 24.348 | 33.060 |
| Block AttnRes | 33.997 | 32.071 | 32.776 | 33.333 | 66.994 | 22.174 | 30.420 |
| Standard Residual | 31.951 | 29.544 | 30.619 | 32.957 | 66.585 | 23.478 | 31.700 |

## Procedure

For each model, reuse the 19 unmodified centered task scores at the same step. Score every example of CommonsenseQA (1,221 questions, 10 demonstrations), AGIEval LSAT-AR (230, 3) and BIG-bench Language Identification (10,000, 10) again. Retain the four-choice CORE splits, gold indices and option order. Remove the lists of lettered options in both examples and targets. Keep the original question stems and follow each by the ARC delimiter (a newline, `Answer`, a colon and a space). The demonstrations end in the correct answer text. Score each candidate answer as a continuation of the target. Use the original shuffle seed 1337 and sample demonstrations excluding the query with seed 1234 plus its shuffled index.

The [CORE scorer](../../nanochat/core_eval.py) tokenizes four prompt-completion pairs. Each score is the mean next-token cross entropy over the suffix after the longest common token prefix. Select the lowest mean and break ties by original index. Keep repeated choices (12 CommonsenseQA items). Apply the historical left crop at 2,048 tokens. This affects 921 language items and no items in the other two tasks. After this conversion, every candidate has at least one scored token. This diagnostic changes the input presentation as well as what is predicted. Its scores should be labelled separately from official CORE.

Use 8 H100s with BF16 and FA3. Each rank scores the four candidates for one item per call. The same prepared inputs are reused for each model. A separate check compared token IDs and loss boundaries against the original evaluation entry point on 220 questions, including cropped cases. All agreed. For the three rescored tasks, subtract 0.25 from raw accuracy and divide by 0.75. Average those three values with the remaining 19 original centered scores. The original letter-based centerings are 0.20, 0.20 and 0.091. DCLM v2 uses 0.403, 0.25 and 0.25, respectively.

## Provenance

The evaluation implementation is from `4ebee99e86bcb7fe80a04e68f2d371bef2ebc9bb`. Delta uses its archived implementation at `ac3381598987c2d170be6550bc79bc5126999206`. The two versions have identical CORE scorer files. All checkpoints use the same tokenizer. Use the dependency lock file from the respective evaluation revision. The NeMo and fast residual training paths are not needed. The CORE bundle SHA-256 is `90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200`.

| Model | Training run or public weights | Revision |
|---|---|---|
| VelRes-Sum | [4dea6de6](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/4dea6de6) | `4ebee99e86bcb7fe80a04e68f2d371bef2ebc9bb` |
| Signed VelRes | [bc249029](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/bc249029) | `c6de49ee23451a094e6c36321e01048585fce917` |
| ChordRes | [61fdbef5](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/61fdbef5) | `2ad650e7ad717aad15e3b004d4ff757dd180d925` |
| MH-Chord | [58c270d6](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/58c270d6) | `5c50c0be7b46cf4d73ce35d8858094e20758377c` |
| Flat Chord | [e3cd477b](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/e3cd477b) | `e53436e50c035f33c214995bfa4c546e175f6c65` |
| Delta (MemRes-D) | [214ba14f](https://wandb.ai/yibozhong657-none/nexttransformer-chordres/runs/214ba14f) | `ac3381598987c2d170be6550bc79bc5126999206` |
| SimpleHC (4 streams) | [NextTransformer/SimpleHC-49B-Tokens](https://huggingface.co/NextTransformer/SimpleHC-49B-Tokens/tree/f19a42e261b01a84775116f4136265002f28665a) | `f19a42e261b01a84775116f4136265002f28665a` |
| Block AttnRes | [NextTransformer/AttnRes-49B-Tokens](https://huggingface.co/NextTransformer/AttnRes-49B-Tokens/tree/8ec27290944614e97ed8f1f1a9ef357eb931fed9) | `8ec27290944614e97ed8f1f1a9ef357eb931fed9` |
| mHC | [NextTransformer/mHC-49B-Tokens](https://huggingface.co/NextTransformer/mHC-49B-Tokens/tree/3960f498f37050e024a8c5c762da26b857d68e93) | `3960f498f37050e024a8c5c762da26b857d68e93` |
| HC | [NextTransformer/HC-49B-Tokens](https://huggingface.co/NextTransformer/HC-49B-Tokens/tree/f6f62729aa2ac8c334c1451d9daca5bdc42ea811) | `f6f62729aa2ac8c334c1451d9daca5bdc42ea811` |
| Dense | [NextTransformer/Dense-Baseline-49B-Tokens](https://huggingface.co/NextTransformer/Dense-Baseline-49B-Tokens/tree/f3a971cf9166fcadac2e794873efb0630d519d3d) | `f3a971cf9166fcadac2e794873efb0630d519d3d` |
| Standard Residual | [NextTransformer/Standard-Residual-49B-Tokens](https://huggingface.co/NextTransformer/Standard-Residual-49B-Tokens/tree/0cc8d72e140914b49e4c4dcdceebb448d2256a23) | `0cc8d72e140914b49e4c4dcdceebb448d2256a23` |
