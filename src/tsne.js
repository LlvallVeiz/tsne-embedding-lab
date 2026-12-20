// Exact t-SNE optimizer: Student-t affinities Q in low-D, KL(P||Q)
// minimized by gradient descent with momentum, early exaggeration and
// per-coordinate adaptive gains (as in the original implementation).
import { computeAffinities } from "./affinities.js";
import { mulberry32, gaussianSampler } from "./rng.js";

export function studentTQ(Y) {
  const n = Y.length;
  const num = Array.from({ length: n }, () => new Float64Array(n));
  let sum = 0;
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      let d2 = 0;
      for (let k = 0; k < Y[i].length; k++) { const d = Y[i][k] - Y[j][k]; d2 += d * d; }
      const v = 1 / (1 + d2); // (1 + ||yi-yj||^2)^-1, 1 dof Student-t kernel
      num[i][j] = v; num[j][i] = v; sum += 2 * v;
    }
  const Q = num.map(row => Float64Array.from(row, v => Math.max(v / sum, 1e-12)));
  for (let i = 0; i < n; i++) Q[i][i] = 0;
  return { Q, num };
}

export function klDivergence(P, Q) {
  let kl = 0;
  for (let i = 0; i < P.length; i++)
    for (let j = 0; j < P.length; j++)
      if (P[i][j] > 0) kl += P[i][j] * Math.log(P[i][j] / Q[i][j]);
  return kl;
}

export function gradient(P, Y) {
  // dC/dy_i = 4 * sum_j (p_ij - q_ij) (y_i - y_j) (1 + ||y_i-y_j||^2)^-1
  const n = Y.length, dim = Y[0].length;
  const { Q, num } = studentTQ(Y);
  const grad = Array.from({ length: n }, () => new Float64Array(dim));
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const coeff = 4 * (P[i][j] - Q[i][j]) * num[i][j];
      for (let k = 0; k < dim; k++) grad[i][k] += coeff * (Y[i][k] - Y[j][k]);
    }
  return { grad, Q };
}

export function tsne(X, opts = {}) {
  const {
    perplexity = 30, dim = 2, iterations = 750, learningRate = 200,
    earlyExaggeration = 12, exaggerationIters = 250, seed = 42,
    initScale = 1e-4, onIteration = null,
  } = opts;
  const n = X.length;
  const { P, sigmas } = computeAffinities(X, perplexity);
  const rng = mulberry32(seed), gauss = gaussianSampler(rng);
  const Y = Array.from({ length: n }, () =>
    Float64Array.from({ length: dim }, () => gauss() * initScale));
  const velocity = Array.from({ length: n }, () => new Float64Array(dim));
  const gains = Array.from({ length: n }, () => new Float64Array(dim).fill(1));
  const klHistory = [];
  const initialKL = klDivergence(P, studentTQ(Y).Q);

  for (let iter = 0; iter < iterations; iter++) {
    const exaggerating = iter < exaggerationIters;
    const momentum = iter < exaggerationIters ? 0.5 : 0.8;
    // During exaggeration, scale P up so clusters form tight early.
    const Peff = exaggerating
      ? P.map(row => Float64Array.from(row, v => v * earlyExaggeration)) : P;
    const { grad, Q } = gradient(Peff, Y);
    for (let i = 0; i < n; i++)
      for (let k = 0; k < dim; k++) {
        // Adaptive gains: grow when gradient sign flips vs velocity.
        const signFlip = Math.sign(grad[i][k]) !== Math.sign(velocity[i][k]);
        gains[i][k] = Math.max(signFlip ? gains[i][k] + 0.2 : gains[i][k] * 0.8, 0.01);
        velocity[i][k] = momentum * velocity[i][k] - learningRate * gains[i][k] * grad[i][k];
        Y[i][k] += velocity[i][k];
      }
    // Keep embedding centered (translation is unidentifiable in KL).
    for (let k = 0; k < dim; k++) {
      let mean = 0; for (let i = 0; i < n; i++) mean += Y[i][k];
      mean /= n; for (let i = 0; i < n; i++) Y[i][k] -= mean;
    }
    if (iter % 50 === 0 || iter === iterations - 1) {
      const kl = klDivergence(P, Q);
      klHistory.push({ iter, kl });
      if (onIteration) onIteration(iter, kl);
    }
  }
  const finalKL = klDivergence(P, studentTQ(Y).Q);
  return { Y: Y.map(r => [...r]), P, sigmas, initialKL, finalKL, klHistory };
}
