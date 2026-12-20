// High-dimensional affinities P (van der Maaten & Hinton, 2008).
// For each point i, a Gaussian bandwidth sigma_i is calibrated by binary
// search so the Shannon entropy of p_{.|i} equals log(perplexity).
import { pairwiseSqDistances } from "./distances.js";

export function conditionalRow(distRow, i, beta) {
  // p_{j|i} proportional to exp(-beta * d_ij^2), beta = 1/(2 sigma^2)
  const n = distRow.length;
  const p = new Float64Array(n);
  let sum = 0;
  for (let j = 0; j < n; j++) {
    if (j === i) continue;
    p[j] = Math.exp(-beta * distRow[j]);
    sum += p[j];
  }
  if (sum === 0) return { p, entropy: 0 };
  let entropy = 0;
  for (let j = 0; j < n; j++) {
    p[j] /= sum;
    if (p[j] > 0) entropy -= p[j] * Math.log(p[j]);
  }
  return { p, entropy };
}

export function calibrateBeta(distRow, i, perplexity, tol = 1e-5, maxIter = 60) {
  const target = Math.log(perplexity);
  let beta = 1, betaMin = -Infinity, betaMax = Infinity;
  let result = conditionalRow(distRow, i, beta);
  for (let iter = 0; iter < maxIter; iter++) {
    const diff = result.entropy - target;
    if (Math.abs(diff) < tol) break;
    if (diff > 0) { // entropy too high -> sharpen (increase beta)
      betaMin = beta;
      beta = betaMax === Infinity ? beta * 2 : (beta + betaMax) / 2;
    } else {
      betaMax = beta;
      beta = betaMin === -Infinity ? beta / 2 : (beta + betaMin) / 2;
    }
    result = conditionalRow(distRow, i, beta);
  }
  return { beta, sigma: Math.sqrt(1 / (2 * beta)), ...result };
}

export function computeAffinities(X, perplexity) {
  const n = X.length;
  if (perplexity >= n) throw new Error(`perplexity (${perplexity}) must be < n (${n})`);
  const D = pairwiseSqDistances(X);
  const P = Array.from({ length: n }, () => new Float64Array(n));
  const sigmas = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const { p, sigma } = calibrateBeta(D[i], i, perplexity);
    sigmas[i] = sigma;
    for (let j = 0; j < n; j++) P[i][j] = p[j];
  }
  // Symmetrize: p_ij = (p_{j|i} + p_{i|j}) / (2n); floor for stability.
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) {
      const v = Math.max((P[i][j] + P[j][i]) / (2 * n), 1e-12);
      P[i][j] = v; P[j][i] = v;
    }
  for (let i = 0; i < n; i++) P[i][i] = 0;
  return { P, sigmas, distances: D };
}
