// Embedding quality metrics from scratch (Venna & Kaski, 2001).
import { pairwiseSqDistances, neighborRanks } from "./distances.js";

function knnSets(D, k) {
  return D.map((row, i) => new Set(
    [...Array(D.length).keys()].filter(j => j !== i)
      .sort((a, b) => row[a] - row[b]).slice(0, k)));
}

export function knnPreservation(X, Y, k = 10) {
  const a = knnSets(pairwiseSqDistances(X), k);
  const b = knnSets(pairwiseSqDistances(Y), k);
  let total = 0;
  for (let i = 0; i < X.length; i++) {
    let hit = 0; for (const j of b[i]) if (a[i].has(j)) hit++;
    total += hit / k;
  }
  return total / X.length;
}

// Trustworthiness: penalizes points that are neighbors in low-D but were
// far in high-D (false neighbors), weighted by high-D rank.
export function trustworthiness(X, Y, k = 10) {
  const n = X.length;
  const Dx = pairwiseSqDistances(X), Dy = pairwiseSqDistances(Y);
  const rankX = neighborRanks(Dx);
  const nnX = knnSets(Dx, k), nnY = knnSets(Dy, k);
  let penalty = 0;
  for (let i = 0; i < n; i++)
    for (const j of nnY[i])
      if (!nnX[i].has(j)) penalty += rankX[i][j] - k;
  return 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * penalty;
}

// Continuity: the dual — penalizes high-D neighbors lost in low-D.
export function continuity(X, Y, k = 10) {
  const n = X.length;
  const Dx = pairwiseSqDistances(X), Dy = pairwiseSqDistances(Y);
  const rankY = neighborRanks(Dy);
  const nnX = knnSets(Dx, k), nnY = knnSets(Dy, k);
  let penalty = 0;
  for (let i = 0; i < n; i++)
    for (const j of nnX[i])
      if (!nnY[i].has(j)) penalty += rankY[i][j] - k;
  return 1 - (2 / (n * k * (2 * n - 3 * k - 1))) * penalty;
}
