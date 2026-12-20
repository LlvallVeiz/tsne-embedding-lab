// Embed 240 points from 4 Gaussian blobs in 20-D; print KL curve + metrics,
// write coordinates to output/embedding.csv.
import { mkdirSync, writeFileSync } from "node:fs";
import { gaussianBlobs, tsne, trustworthiness, continuity, knnPreservation } from "../src/index.js";

const { X, labels } = gaussianBlobs({});
console.log(`Dataset: ${X.length} points, ${X[0].length}-D, 4 clusters`);
const res = tsne(X, {
  perplexity: 30, iterations: 750, seed: 42,
  onIteration: (iter, kl) => console.log(`  iter ${String(iter).padStart(3)}  KL = ${kl.toFixed(4)}`),
});
console.log(`KL divergence: ${res.initialKL.toFixed(4)} -> ${res.finalKL.toFixed(4)}`);
console.log(`Trustworthiness (k=10): ${trustworthiness(X, res.Y, 10).toFixed(4)}`);
console.log(`Continuity      (k=10): ${continuity(X, res.Y, 10).toFixed(4)}`);
console.log(`kNN preservation(k=10): ${knnPreservation(X, res.Y, 10).toFixed(4)}`);
mkdirSync(new URL("../output", import.meta.url), { recursive: true });
const csv = ["x,y,label", ...res.Y.map((p, i) => `${p[0].toFixed(6)},${p[1].toFixed(6)},${labels[i]}`)].join("\n");
writeFileSync(new URL("../output/embedding.csv", import.meta.url), csv + "\n");
console.log("Wrote output/embedding.csv");
