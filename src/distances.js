// Pairwise squared Euclidean distances, O(n^2 * d).
export function pairwiseSqDistances(X) {
  const n = X.length;
  const D = Array.from({ length: n }, () => new Float64Array(n));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      let s = 0;
      for (let k = 0; k < X[i].length; k++) { const d = X[i][k] - X[j][k]; s += d * d; }
      D[i][j] = s; D[j][i] = s;
    }
  }
  return D;
}
export function neighborRanks(D) {
  // ranks[i][j] = rank of j among i's neighbors (1 = nearest), excluding i.
  const n = D.length;
  const ranks = Array.from({ length: n }, () => new Int32Array(n));
  for (let i = 0; i < n; i++) {
    const order = [...Array(n).keys()].filter(j => j !== i).sort((a, b) => D[i][a] - D[i][b]);
    order.forEach((j, idx) => { ranks[i][j] = idx + 1; });
  }
  return ranks;
}
