# tsne-embedding-lab

**t-SNE dimensionality reduction from first principles in JavaScript** — perplexity-calibrated Gaussian affinities, Student-t low-dimensional embedding, KL-divergence optimization with momentum and early exaggeration, plus trustworthiness / continuity metrics, all implemented from scratch with zero dependencies. Keywords: t-SNE, manifold learning, dimensionality reduction, data visualization, perplexity, KL divergence, machine learning from scratch.

Built by [Muhammad Rivaldy Pratama](https://github.com/LlvallVeiz) (LlvallVeiz).

## What it does

Given high-dimensional points, t-SNE (van der Maaten & Hinton, 2008) builds a probability distribution over neighbor pairs in the original space — each point's Gaussian bandwidth is binary-searched so its neighborhood entropy equals `log(perplexity)` — then moves 2-D points until their Student-t neighbor probabilities match, minimizing KL divergence. The heavy-tailed Student-t kernel solves the crowding problem that breaks plain SNE in 2-D.

Implemented here, end to end:

- Per-point bandwidth calibration by binary search on Shannon entropy
- Symmetrized affinities `p_ij = (p_{j|i} + p_{i|j}) / (2n)`
- Exact gradient (verified against finite differences in tests)
- Gradient descent with momentum, adaptive gains, early exaggeration (x12, 250 iters)
- Trustworthiness, continuity, and kNN-preservation metrics from scratch
- Datasets: Gaussian blobs in 20-D, clusters on a 10-D sphere, Swiss roll
- Deterministic seeded RNG — every number below reproduces exactly

## Results (actual runs, seed 42)

Main example — 240 points, 4 Gaussian blobs in 20-D, perplexity 30, 750 iterations:

| Metric | Value |
|---|---|
| KL divergence | 1.9887 -> **0.3946** |
| Trustworthiness (k=10) | **0.9634** |
| Continuity (k=10) | **0.9649** |
| kNN preservation (k=10) | 0.4763 |

Perplexity sweep (`npm run sweep`, same data and seed, only perplexity varies):

| Dataset | Perplexity | Final KL | Trustworthiness | Continuity | kNN@10 |
|---|---|---|---|---|---|
| blobs-20D (n=240) | 5 | 0.9079 | 0.9436 | 0.9444 | 0.4042 |
| blobs-20D (n=240) | 30 | 0.3946 | **0.9634** | 0.9649 | **0.4763** |
| blobs-20D (n=240) | 50 | 0.0938 | 0.9594 | **0.9680** | 0.4242 |
| sphere-10D (n=150) | 5 | 0.9683 | 0.9327 | 0.9211 | 0.4633 |
| sphere-10D (n=150) | 30 | 0.2339 | **0.9639** | **0.9633** | **0.5667** |
| sphere-10D (n=150) | 50 | 0.0079 | 0.9498 | 0.9614 | 0.4700 |

Trustworthiness peaks at perplexity 30 on both datasets: too small fragments structure, too large merges it. Final KL is **not** comparable across perplexities (P itself changes), which is exactly the misreading Wattenberg et al. (Distill, 2016) warn about. kNN@10 stays moderate because within a 20-D blob, exact neighbor identity is near-arbitrary even when neighborhood structure is faithfully preserved (hence trustworthiness ~0.96).

## Usage

```bash
npm test          # 11 tests, node --test
npm run example   # embed blobs, print KL curve + metrics, write output/embedding.csv
npm run sweep     # perplexity 5 / 30 / 50 on two datasets
```

```js
import { gaussianBlobs, tsne, trustworthiness } from "./src/index.js";
const { X, labels } = gaussianBlobs({});
const { Y, finalKL } = tsne(X, { perplexity: 30, iterations: 750, seed: 42 });
console.log(finalKL, trustworthiness(X, Y, 10));
```

Example output (abridged, real run):

```
Dataset: 240 points, 20-D, 4 clusters
  iter   0  KL = 1.9887
  iter 250  KL = 1.7635
  iter 400  KL = 0.3986
  iter 749  KL = 0.3946
KL divergence: 1.9887 -> 0.3946
Trustworthiness (k=10): 0.9634
Continuity      (k=10): 0.9649
kNN preservation(k=10): 0.4763
Wrote output/embedding.csv
```

## Project structure

```
src/        rng, distances, affinities, tsne optimizer, metrics, datasets
test/       entropy calibration, gradient vs finite differences, metrics, end-to-end
examples/   embed-blobs.js (CSV output), perplexity-sweep.js
docs/       RESEARCH.md (sources), DESIGN.md (decisions, complexity)
```

## Skills demonstrated

Machine learning from first principles, numerical optimization (momentum, adaptive gains, early exaggeration), entropy/perplexity calibration via binary search, KL divergence, gradient verification with finite differences, embedding-quality metrics (trustworthiness/continuity), deterministic experiment design, Node.js ES modules with zero dependencies, unit testing with `node --test`.

## Limitations

- Exact O(n^2) algorithm: fine for hundreds of points, impractical beyond a few thousand (production tools use Barnes-Hut or FFT approximations).
- Perplexity must be chosen; results change qualitatively with it, and cluster sizes / inter-cluster distances in the map are not meaningful — only local structure is preserved.
- Non-convex objective: different seeds can give different maps; global distances are not preserved.
- Euclidean distances only; no precomputed-distance or cosine input.

## References

See [docs/RESEARCH.md](docs/RESEARCH.md): van der Maaten & Hinton (JMLR 2008), Wattenberg et al. (Distill 2016), scikit-learn TSNE docs, Venna & Kaski (2001).

## License

MIT
