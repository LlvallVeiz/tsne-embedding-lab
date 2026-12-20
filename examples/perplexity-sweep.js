// Perplexity sweep: too small fragments clusters, too large merges them
// (Wattenberg et al., Distill 2016). Same data + seed, only perplexity varies.
import { gaussianBlobs, sphereClusters, tsne, trustworthiness, continuity, knnPreservation } from "../src/index.js";

for (const [name, data] of [["blobs-20D", gaussianBlobs({})], ["sphere-10D", sphereClusters({})]]) {
  console.log(`\n${name}: n=${data.X.length}`);
  console.log("perplexity | final KL | trustworthiness | continuity | kNN@10");
  for (const perplexity of [5, 30, 50]) {
    const res = tsne(data.X, { perplexity, iterations: 750, seed: 42 });
    console.log(
      `${String(perplexity).padStart(10)} | ${res.finalKL.toFixed(4).padStart(8)} | ` +
      `${trustworthiness(data.X, res.Y, 10).toFixed(4).padStart(15)} | ` +
      `${continuity(data.X, res.Y, 10).toFixed(4).padStart(10)} | ` +
      knnPreservation(data.X, res.Y, 10).toFixed(4));
  }
}
