# Research notes

## The algorithm

t-SNE (t-distributed Stochastic Neighbor Embedding) converts pairwise
distances in high dimensions into probabilities and finds low-dimensional
points whose Student-t probabilities match them as closely as possible,
measured by KL divergence.

1. **Conditional affinities.** For each point i, `p_{j|i}` is a Gaussian
   over squared distances with a per-point bandwidth `sigma_i`. The
   bandwidth is calibrated so the Shannon entropy of the row equals
   `log(perplexity)` — perplexity is roughly the effective number of
   neighbors each point considers. Dense regions get small sigmas, sparse
   regions large ones. This repo solves for `beta = 1/(2 sigma^2)` by
   binary search (`src/affinities.js`).
2. **Symmetrization.** `p_ij = (p_{j|i} + p_{i|j}) / (2n)`, so every point
   contributes equal total probability mass and outliers are not ignored.
3. **Low-dimensional affinities.** `q_ij` uses a Student-t kernel with one
   degree of freedom, `(1 + ||y_i - y_j||^2)^-1`, normalized over all
   pairs. The heavy tail is the fix for the *crowding problem*: in 2-D
   there is not enough room at moderate distances, so moderately-distant
   high-D points are allowed to sit much farther apart in the map.
4. **Optimization.** Gradient descent on `KL(P || Q)` with momentum,
   per-coordinate adaptive gains, and *early exaggeration* (P multiplied
   by 12 for the first 250 iterations) so tight clusters form before the
   map settles. The exact gradient is verified against central finite
   differences in `test/gradient.test.js`.

## Reading a t-SNE plot honestly

Wattenberg, Viégas & Johnson (Distill, 2016) document the traps this lab's
perplexity sweep demonstrates numerically:

- Cluster **sizes and inter-cluster distances are not meaningful**; only
  local neighborhood structure is preserved.
- **Perplexity changes the picture**: too small fragments real clusters,
  too large merges distinct ones. In our sweep, trustworthiness peaks at
  perplexity 30 on both datasets and drops at 5 and 50.
- KL values across different perplexities are **not comparable**, because
  P itself changes — lower KL at perplexity 50 does not mean a "better"
  embedding.
- Random initialization matters; this lab fixes a seed for reproducibility.

## Metrics used here

Trustworthiness and continuity (Venna & Kaski, 2001) penalize false
neighbors and lost neighbors respectively, weighted by neighbor rank;
kNN preservation is the plain overlap fraction of k-nearest-neighbor sets.
An identity embedding scores 1.0 on all three (tested); a random
embedding scores ~0.53 trustworthiness on our blob data (tested).

## Sources

- van der Maaten, L. & Hinton, G. (2008). Visualizing Data using t-SNE.
  *Journal of Machine Learning Research* 9, 2579-2605.
  https://www.jmlr.org/papers/v9/vandermaaten08a.html
- Wattenberg, M., Viégas, F. & Johnson, I. (2016). How to Use t-SNE
  Effectively. *Distill*. https://distill.pub/2016/misread-tsne/
- scikit-learn documentation, `sklearn.manifold.TSNE` (parameter
  conventions: perplexity, early exaggeration, learning rate).
  https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
- Venna, J. & Kaski, S. (2001). Neighborhood Preservation in Nonlinear
  Projection Methods: An Experimental Study. *ICANN 2001*, LNCS 2130.
  https://doi.org/10.1007/3-540-44668-0_68
