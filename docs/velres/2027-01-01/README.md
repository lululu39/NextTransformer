# Residual use on 14 frozen Dense checkpoints

[Protocol and interpretation](../../runs/2027-01-01-residual-use.md).
All CSV BPB changes use native BPB units. Multiply by 1,000 to match
the report. Confidence intervals condition on one model seed.

- `quality.csv` compares common-sample BPB with original CORE and the existing three-task text variant.
- `geometry.csv` reports uncentered and centered slot statistics and input cosines. Ignore slot cosine for Standard.
- `effects.csv` gives single-cut state edits and gate edits. A negative amount on a compression row denotes the permutation control. Site −1 means all three four-read windows at once.
- `scale.csv` compares norm matching at 25% and smaller 5% changes on the same inputs.
- `routing.csv` contains past-read energy beyond ranks 1, 2 and 4. Read the rows marked observed and avg for the natural path. The shared controls hold the recorded trajectory fixed.
- `tail.csv` tests sensitivity to the discarded read components beyond rank 1 or 2. Standard is an exact zero control.
- `gate_profiles.csv`, `profile_contrasts.csv` and `gate_orders.csv` test the distribution over groups at fixed token mean. Eligible pairs have a calibration gap above 0.05, a screening threshold. A strong reversal also exceeds 0.05 on the token.
- `survival.csv` and `survival_windows.csv` give direct transmission only. HC and mHC report gains of singular directions in the zero-sum contrast subspace. VelRes reports ordered velocity group gains. Their axes differ.
- `adaptive.csv` compares a group picked from calibration rows per starting depth to a token-wise oracle, with no access to the prediction target.
- `checkpoints.json` records the training source or released model revision for each checkpoint.

A single frozen-model edit cannot rank architectures that might be trained under different constraints.
