# Block AttnRes without attention value embeddings

Keep the original full-attention Block AttnRes backbone, group layout, depth queries, final depth read, input embedding and smear. Remove the 12 native attention value tables and their 12 gates. At initialization, copy all remaining tensors from a fresh VE-on reference using the same seed to account for the removed RNG draws. The Torch path and the opt-in residual kernel backend use the same state dictionary.
