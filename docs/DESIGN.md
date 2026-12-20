# Design

## Layout

- `src/rng.js` — mulberry32 seeded RNG + Box-Muller Gaussian sampler;
  every experiment is deterministic for a fixed seed.
- `src/distances.js` — pairwise squared distances and neighbor ranks.
- `src/affinities.js` — per-point bandwidth calibration by binary search
  on entropy, symmetrized P.
- `src/tsne.js` — Student-t Q, KL divergence, exact gradient, optimizer
  (momentum + adaptive gains + early exaggeration).
- `src/metrics.js` — trustworthiness, continuity, kNN preservation.
- `src/datasets.js` — Gaussian blobs (20-D), clusters on a 10-D sphere,
  Swiss roll (3-D manifold).
- `examples/` — runnable embedding + perplexity sweep; the first writes
  `output/embedding.csv`.

## Decisions

- **Exact O(n^2) t-SNE, no Barnes-Hut / FFT approximation.** The point is
  to see every term of the algorithm; n in the hundreds runs in seconds.
  This caps practical size around a few thousand points.
- **Zero dependencies, plain arrays + Float64Array rows.** No build step;
  `node --test` is the whole toolchain.
- **Gradient verified numerically** (central finite differences,
  tolerance 1e-5) rather than trusted from the paper's formula.
- **Embedding re-centered each iteration** because KL is translation
  invariant and drift wastes numeric range.
- **Probability floors (1e-12)** keep `log(P/Q)` finite.

## Complexity

Each iteration is O(n^2 * dim); memory is O(n^2) for P, Q and distances.
750 iterations on n=240 takes ~7 s in Node on this machine.
