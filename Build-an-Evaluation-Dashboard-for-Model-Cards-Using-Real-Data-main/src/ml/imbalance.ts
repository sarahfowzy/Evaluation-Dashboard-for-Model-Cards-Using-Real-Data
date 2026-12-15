import { createRng } from './split';

export type ImbalanceStrategy = 'none' | 'class_weight' | 'smote';

export interface BalancedTrainingSet {
  X: number[][];
  y: number[];
  sampleWeights: number[];
  effectivePositiveCount: number;
  effectiveNegativeCount: number;
  syntheticSamplesAdded: number;
  positiveWeight: number;
  negativeWeight: number;
}

function euclideanDistanceSq(a: number[], b: number[]): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sum += d * d;
  }
  return sum;
}

/**
 * Applies class imbalance mitigation strictly to the training set.
 * - 'none': Uniform weights (1.0 for every sample)
 * - 'class_weight': Inverse frequency balanced weights w_c = N / (2 * N_c)
 * - 'smote': Synthetic Minority Over-sampling Technique (k=5 neighbors) to reach 1:1 balance
 */
export function prepareImbalanceHandling(
  XTrain: number[][],
  yTrain: number[],
  strategy: ImbalanceStrategy,
  seed: number
): BalancedTrainingSet {
  const n = yTrain.length;
  let posCount = 0;
  for (let i = 0; i < n; i++) {
    if (yTrain[i] === 1) posCount++;
  }
  const negCount = n - posCount;

  if (strategy === 'none') {
    return {
      X: XTrain,
      y: yTrain,
      sampleWeights: new Array<number>(n).fill(1),
      effectivePositiveCount: posCount,
      effectiveNegativeCount: negCount,
      syntheticSamplesAdded: 0,
      positiveWeight: 1,
      negativeWeight: 1,
    };
  }

  if (strategy === 'class_weight') {
    const wPos = n / (2 * Math.max(1, posCount));
    const wNeg = n / (2 * Math.max(1, negCount));
    const sampleWeights = yTrain.map((label) => (label === 1 ? wPos : wNeg));
    return {
      X: XTrain,
      y: yTrain,
      sampleWeights,
      effectivePositiveCount: posCount,
      effectiveNegativeCount: negCount,
      syntheticSamplesAdded: 0,
      positiveWeight: wPos,
      negativeWeight: wNeg,
    };
  }

  // SMOTE oversampling on minority class
  const rng = createRng(seed + 101);
  const minorityIndices: number[] = [];
  for (let i = 0; i < n; i++) {
    if (yTrain[i] === 1) minorityIndices.push(i);
  }

  const needed = Math.max(0, negCount - posCount);
  const XAug = XTrain.slice();
  const yAug = yTrain.slice();

  if (minorityIndices.length >= 2 && needed > 0) {
    const k = Math.min(5, minorityIndices.length - 1);
    // Precompute k-nearest minority neighbors for each minority sample
    const neighborLists: number[][] = minorityIndices.map((idxA, posA) => {
      const dists: Array<{ idx: number; d: number }> = [];
      for (let posB = 0; posB < minorityIndices.length; posB++) {
        if (posA === posB) continue;
        const idxB = minorityIndices[posB];
        dists.push({ idx: idxB, d: euclideanDistanceSq(XTrain[idxA], XTrain[idxB]) });
      }
      dists.sort((u, v) => u.d - v.d);
      return dists.slice(0, k).map((item) => item.idx);
    });

    const dim = XTrain[0].length;
    for (let s = 0; s < needed; s++) {
      const pickPos = Math.floor(rng() * minorityIndices.length);
      const baseIdx = minorityIndices[pickPos];
      const neighbors = neighborLists[pickPos];
      const neighborIdx = neighbors[Math.floor(rng() * neighbors.length)];
      const alpha = rng();

      const synth = new Array<number>(dim);
      const baseVec = XTrain[baseIdx];
      const neighVec = XTrain[neighborIdx];
      for (let j = 0; j < dim; j++) {
        synth[j] = baseVec[j] + alpha * (neighVec[j] - baseVec[j]);
      }
      XAug.push(synth);
      yAug.push(1);
    }
  }

  // Shuffle augmented training set
  for (let i = XAug.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmpX = XAug[i];
    XAug[i] = XAug[j];
    XAug[j] = tmpX;
    const tmpY = yAug[i];
    yAug[i] = yAug[j];
    yAug[j] = tmpY;
  }

  return {
    X: XAug,
    y: yAug,
    sampleWeights: new Array<number>(XAug.length).fill(1),
    effectivePositiveCount: posCount + needed,
    effectiveNegativeCount: negCount,
    syntheticSamplesAdded: needed,
    positiveWeight: 1,
    negativeWeight: 1,
  };
}
