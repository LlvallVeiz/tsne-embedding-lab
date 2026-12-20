import { test } from "node:test";
import assert from "node:assert/strict";
import { computeAffinities, calibrateBeta } from "../src/affinities.js";
import { pairwiseSqDistances } from "../src/distances.js";
import { gaussianBlobs } from "../src/datasets.js";

test("perplexity calibration hits target entropy log(perplexity)", () => {
  const { X } = gaussianBlobs({ nPerCluster: 25 });
  const D = pairwiseSqDistances(X);
  for (const perp of [5, 15, 30]) {
    const { entropy } = calibrateBeta(D[0], 0, perp);
    assert.ok(Math.abs(entropy - Math.log(perp)) < 1e-3, `perp=${perp} H=${entropy}`);
  }
});
test("symmetrized P sums to ~1, symmetric, zero diagonal", () => {
  const { X } = gaussianBlobs({ nPerCluster: 20 });
  const { P } = computeAffinities(X, 10);
  let sum = 0;
  for (let i = 0; i < X.length; i++) {
    assert.equal(P[i][i], 0);
    for (let j = 0; j < X.length; j++) { sum += P[i][j]; assert.equal(P[i][j], P[j][i]); }
  }
  assert.ok(Math.abs(sum - 1) < 1e-6, `sum=${sum}`);
});
test("denser regions get smaller sigma", () => {
  // Point 0 in a tight clump, last point isolated far away.
  const X = [[0,0],[0.01,0],[0,0.01],[0.01,0.01],[-0.01,0],[50,50],[60,40],[40,60],[55,55],[45,45]];
  const { sigmas } = computeAffinities(X, 3);
  assert.ok(sigmas[0] < sigmas[5], `${sigmas[0]} !< ${sigmas[5]}`);
});
test("perplexity >= n throws", () => {
  assert.throws(() => computeAffinities([[0],[1],[2]], 3), /perplexity/);
});
