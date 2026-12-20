import { test } from "node:test";
import assert from "node:assert/strict";
import { tsne } from "../src/tsne.js";
import { gaussianBlobs, swissRoll } from "../src/datasets.js";
import { knnPreservation, trustworthiness } from "../src/metrics.js";

test("KL decreases substantially and clusters are preserved", () => {
  const { X } = gaussianBlobs({ nPerCluster: 40 });
  const res = tsne(X, { perplexity: 20, iterations: 500, seed: 42 });
  assert.ok(res.finalKL < res.initialKL * 0.5, `${res.initialKL} -> ${res.finalKL}`);
  assert.ok(trustworthiness(X, res.Y, 10) > 0.9);
  assert.ok(knnPreservation(X, res.Y, 10) > 0.5);
});
test("deterministic for a fixed seed", () => {
  const { X } = gaussianBlobs({ nPerCluster: 15 });
  const a = tsne(X, { perplexity: 10, iterations: 100, seed: 9 });
  const b = tsne(X, { perplexity: 10, iterations: 100, seed: 9 });
  assert.deepEqual(a.Y, b.Y);
  assert.equal(a.finalKL, b.finalKL);
});
test("swiss roll embeds with finite coordinates and lower KL", () => {
  const { X } = swissRoll({ n: 150 });
  const res = tsne(X, { perplexity: 20, iterations: 400, seed: 42 });
  assert.ok(res.Y.flat().every(Number.isFinite));
  assert.ok(res.finalKL < res.initialKL);
});
