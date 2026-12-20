import { test } from "node:test";
import assert from "node:assert/strict";
import { trustworthiness, continuity, knnPreservation } from "../src/metrics.js";
import { gaussianBlobs } from "../src/datasets.js";

test("identity embedding scores a perfect 1 on all metrics", () => {
  const { X } = gaussianBlobs({ nPerCluster: 20, dim: 2 });
  assert.ok(Math.abs(trustworthiness(X, X, 5) - 1) < 1e-12);
  assert.ok(Math.abs(continuity(X, X, 5) - 1) < 1e-12);
  assert.equal(knnPreservation(X, X, 5), 1);
});
test("random embedding scores much worse than identity", async () => {
  const { mulberry32 } = await import("../src/rng.js");
  const { X } = gaussianBlobs({ nPerCluster: 20, dim: 2 });
  const rng = mulberry32(5);
  const random = X.map(() => [rng() * 10, rng() * 10]);
  assert.ok(trustworthiness(X, random, 5) < 0.7);
  assert.ok(continuity(X, random, 5) < 0.7);
  assert.ok(knnPreservation(X, random, 5) < 0.5);
});
