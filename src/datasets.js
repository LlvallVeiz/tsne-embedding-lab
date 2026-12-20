// Synthetic high-dimensional datasets with known structure.
import { mulberry32, gaussianSampler } from "./rng.js";

export function gaussianBlobs({ nPerCluster = 60, clusters = 4, dim = 20, spread = 1, centerScale = 6, seed = 7 } = {}) {
  const rng = mulberry32(seed), gauss = gaussianSampler(rng);
  const centers = Array.from({ length: clusters }, () =>
    Array.from({ length: dim }, () => gauss() * centerScale));
  const X = [], labels = [];
  for (let c = 0; c < clusters; c++)
    for (let i = 0; i < nPerCluster; i++) {
      X.push(centers[c].map(v => v + gauss() * spread));
      labels.push(c);
    }
  return { X, labels };
}

export function sphereClusters({ nPerCluster = 50, clusters = 3, dim = 10, noise = 0.08, seed = 11 } = {}) {
  // Cluster centers on the unit sphere in R^dim; points jittered then
  // re-normalized, so structure lives on a curved manifold.
  const rng = mulberry32(seed), gauss = gaussianSampler(rng);
  const normalize = v => { const m = Math.hypot(...v); return v.map(x => x / m); };
  const centers = Array.from({ length: clusters }, () =>
    normalize(Array.from({ length: dim }, () => gauss())));
  const X = [], labels = [];
  for (let c = 0; c < clusters; c++)
    for (let i = 0; i < nPerCluster; i++) {
      X.push(normalize(centers[c].map(v => v + gauss() * noise)));
      labels.push(c);
    }
  return { X, labels };
}

export function swissRoll({ n = 300, noise = 0.05, seed = 3 } = {}) {
  // Classic 2-D manifold rolled in 3-D; label = position along the roll.
  const rng = mulberry32(seed), gauss = gaussianSampler(rng);
  const X = [], labels = [];
  for (let i = 0; i < n; i++) {
    const t = 1.5 * Math.PI * (1 + 2 * rng());
    const h = 10 * rng();
    X.push([
      t * Math.cos(t) + gauss() * noise,
      h + gauss() * noise,
      t * Math.sin(t) + gauss() * noise,
    ]);
    labels.push(Math.floor(((t / Math.PI) - 1.5) / 3 * 4));
  }
  return { X, labels };
}
