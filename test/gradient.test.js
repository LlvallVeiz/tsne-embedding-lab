import { test } from "node:test";
import assert from "node:assert/strict";
import { computeAffinities } from "../src/affinities.js";
import { gradient, klDivergence, studentTQ } from "../src/tsne.js";
import { gaussianBlobs } from "../src/datasets.js";
import { mulberry32, gaussianSampler } from "../src/rng.js";

test("analytic gradient matches central finite differences", () => {
  const { X } = gaussianBlobs({ nPerCluster: 8, clusters: 3, dim: 5 });
  const { P } = computeAffinities(X, 5);
  const rng = mulberry32(1), gauss = gaussianSampler(rng);
  const Y = X.map(() => Float64Array.from([gauss(), gauss()]));
  const { grad } = gradient(P, Y);
  const eps = 1e-6;
  for (const [i, k] of [[0,0],[3,1],[10,0],[23,1]]) {
    const orig = Y[i][k];
    Y[i][k] = orig + eps; const plus = klDivergence(P, studentTQ(Y).Q);
    Y[i][k] = orig - eps; const minus = klDivergence(P, studentTQ(Y).Q);
    Y[i][k] = orig;
    const fd = (plus - minus) / (2 * eps);
    assert.ok(Math.abs(fd - grad[i][k]) < 1e-5, `(${i},${k}) fd=${fd} analytic=${grad[i][k]}`);
  }
});
test("Q sums to ~1 and KL is non-negative", () => {
  const { X } = gaussianBlobs({ nPerCluster: 10, clusters: 2, dim: 4 });
  const { P } = computeAffinities(X, 5);
  const Y = X.map((_, i) => Float64Array.from([Math.cos(i), Math.sin(i)]));
  const { Q } = studentTQ(Y);
  let sum = 0; for (const row of Q) for (const v of row) sum += v;
  assert.ok(Math.abs(sum - 1) < 1e-9);
  assert.ok(klDivergence(P, Q) >= -1e-9);
});
