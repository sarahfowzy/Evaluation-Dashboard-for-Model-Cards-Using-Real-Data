import { createRng } from './split';

export type ModelId = 'logistic_regression' | 'random_forest' | 'gradient_boosting';

export interface FeatureImportance {
  feature: string;
  importance: number; // normalized 0..1
  signedEffect?: number; // for linear models
}

export interface TrainedClassifierResult {
  modelId: ModelId;
  name: string;
  shortName: string;
  family: string;
  description: string;
  hyperparameters: string;
  color: string;
  testProbabilities: number[];
  trainDurationMs: number;
  featureImportances: FeatureImportance[];
}

function sigmoid(z: number): number {
  if (z > 30) return 1 - 1e-13;
  if (z < -30) return 1e-13;
  return 1 / (1 + Math.exp(-z));
}

function clampProb(p: number): number {
  return Math.min(1 - 1e-7, Math.max(1e-7, p));
}

/**
 * 1. L2-Regularized Logistic Regression trained via Adam optimization
 * with per-sample weights for class-imbalance handling.
 */
export function trainLogisticRegression(
  XTrain: number[][],
  yTrain: number[],
  sampleWeights: number[],
  XTest: number[][],
  featureNames: string[],
  l2Lambda = 0.015,
  epochs = 160
): TrainedClassifierResult {
  const t0 = performance.now();
  const n = XTrain.length;
  const p = XTrain[0]?.length ?? 0;

  const weights = new Float64Array(p);
  let bias = 0;

  // Initialize bias to weighted log-odds prior
  let wPos = 0;
  let wNeg = 0;
  for (let i = 0; i < n; i++) {
    if (yTrain[i] === 1) wPos += sampleWeights[i];
    else wNeg += sampleWeights[i];
  }
  bias = Math.log(Math.max(1e-6, wPos) / Math.max(1e-6, wNeg));

  const mW = new Float64Array(p);
  const vW = new Float64Array(p);
  let mB = 0;
  let vB = 0;
  const lr = 0.06;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  let totalWeight = 0;
  for (let i = 0; i < n; i++) totalWeight += sampleWeights[i];
  const invTotalWeight = 1 / Math.max(1e-9, totalWeight);

  const gradW = new Float64Array(p);

  for (let epoch = 1; epoch <= epochs; epoch++) {
    gradW.fill(0);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const row = XTrain[i];
      let z = bias;
      for (let j = 0; j < p; j++) {
        z += weights[j] * row[j];
      }
      const prob = sigmoid(z);
      const err = (prob - yTrain[i]) * sampleWeights[i];
      gradB += err;
      for (let j = 0; j < p; j++) {
        gradW[j] += err * row[j];
      }
    }

    const b1Pow = 1 - Math.pow(beta1, epoch);
    const b2Pow = 1 - Math.pow(beta2, epoch);

    const gB = gradB * invTotalWeight;
    mB = beta1 * mB + (1 - beta1) * gB;
    vB = beta2 * vB + (1 - beta2) * gB * gB;
    bias -= (lr * (mB / b1Pow)) / (Math.sqrt(vB / b2Pow) + eps);

    for (let j = 0; j < p; j++) {
      const g = gradW[j] * invTotalWeight + l2Lambda * weights[j];
      mW[j] = beta1 * mW[j] + (1 - beta1) * g;
      vW[j] = beta2 * vW[j] + (1 - beta2) * g * g;
      weights[j] -= (lr * (mW[j] / b1Pow)) / (Math.sqrt(vW[j] / b2Pow) + eps);
    }
  }

  const testProbabilities = XTest.map((row) => {
    let z = bias;
    for (let j = 0; j < p; j++) z += weights[j] * row[j];
    return sigmoid(z);
  });

  // Normalized absolute standardized coefficients as feature importances
  let maxAbs = 1e-9;
  for (let j = 0; j < p; j++) {
    maxAbs = Math.max(maxAbs, Math.abs(weights[j]));
  }
  const featureImportances: FeatureImportance[] = featureNames
    .map((feature, j) => ({
      feature,
      importance: Math.abs(weights[j]) / maxAbs,
      signedEffect: weights[j],
    }))
    .sort((a, b) => b.importance - a.importance);

  return {
    modelId: 'logistic_regression',
    name: 'Logistic Regression (L2)',
    shortName: 'Logistic Reg.',
    family: 'Linear Generalized Model',
    description:
      'Calibrated linear probability estimator with L2 regularization. Directly scales class log-loss via sample weights or SMOTE.',
    hyperparameters: 'L2 penalty λ=0.015 · Adam 160 epochs · Standardized inputs',
    color: '#2563EB',
    testProbabilities,
    trainDurationMs: performance.now() - t0,
    featureImportances,
  };
}

// ---------- CART Classification Tree for Random Forest ----------

interface ClassTreeNode {
  leafProb?: number;
  featureIdx?: number;
  threshold?: number;
  left?: ClassTreeNode;
  right?: ClassTreeNode;
}

function buildClassificationTree(
  X: number[][],
  y: number[],
  w: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeatures: number,
  numFeatures: number,
  rng: () => number,
  importancesOut: Float64Array
): ClassTreeNode {
  let wPos = 0;
  let wTotal = 0;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    wTotal += w[idx];
    if (y[idx] === 1) wPos += w[idx];
  }

  const pParent = wTotal > 0 ? wPos / wTotal : 0.5;
  if (
    depth >= maxDepth ||
    indices.length < minSamplesLeaf * 2 ||
    pParent <= 1e-6 ||
    pParent >= 1 - 1e-6
  ) {
    return { leafProb: pParent };
  }

  const parentGini = 2 * pParent * (1 - pParent);

  // Sample random subset of features
  const featPool = new Array<number>(numFeatures);
  for (let j = 0; j < numFeatures; j++) featPool[j] = j;
  for (let j = 0; j < maxFeatures; j++) {
    const swap = j + Math.floor(rng() * (numFeatures - j));
    const tmp = featPool[j];
    featPool[j] = featPool[swap];
    featPool[swap] = tmp;
  }

  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (let f = 0; f < maxFeatures; f++) {
    const featIdx = featPool[f];
    // Sort local indices along featIdx
    const sorted = indices.slice().sort((a, b) => X[a][featIdx] - X[b][featIdx]);

    let leftWPos = 0;
    let leftWTotal = 0;

    for (let s = 0; s < sorted.length - 1; s++) {
      const idx = sorted[s];
      const nextIdx = sorted[s + 1];
      leftWTotal += w[idx];
      if (y[idx] === 1) leftWPos += w[idx];

      if (s + 1 < minSamplesLeaf || sorted.length - (s + 1) < minSamplesLeaf) continue;
      const valA = X[idx][featIdx];
      const valB = X[nextIdx][featIdx];
      if (valB - valA <= 1e-9) continue;

      const rightWTotal = wTotal - leftWTotal;
      const rightWPos = wPos - leftWPos;
      if (leftWTotal <= 0 || rightWTotal <= 0) continue;

      const pL = leftWPos / leftWTotal;
      const pR = rightWPos / rightWTotal;
      const giniL = 2 * pL * (1 - pL);
      const giniR = 2 * pR * (1 - pR);

      const weightedChildGini = (leftWTotal / wTotal) * giniL + (rightWTotal / wTotal) * giniR;
      const gain = parentGini - weightedChildGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = featIdx;
        bestThreshold = 0.5 * (valA + valB);
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-7) {
    return { leafProb: pParent };
  }

  importancesOut[bestFeature] += wTotal * bestGain;

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    if (X[idx][bestFeature] <= bestThreshold) leftIndices.push(idx);
    else rightIndices.push(idx);
  }

  if (leftIndices.length < minSamplesLeaf || rightIndices.length < minSamplesLeaf) {
    return { leafProb: pParent };
  }

  return {
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: buildClassificationTree(
      X,
      y,
      w,
      leftIndices,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      numFeatures,
      rng,
      importancesOut
    ),
    right: buildClassificationTree(
      X,
      y,
      w,
      rightIndices,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      numFeatures,
      rng,
      importancesOut
    ),
  };
}

function predictClassificationTree(node: ClassTreeNode, row: number[]): number {
  let curr = node;
  while (curr.leafProb === undefined) {
    curr = row[curr.featureIdx!] <= curr.threshold! ? curr.left! : curr.right!;
  }
  return curr.leafProb;
}

/**
 * 2. Random Forest Classifier (CART ensemble with bootstrap sampling,
 * sqrt(p) feature subsampling, and weighted Gini impurity).
 */
export function trainRandomForest(
  XTrain: number[][],
  yTrain: number[],
  sampleWeights: number[],
  XTest: number[][],
  featureNames: string[],
  seed: number,
  nTrees = 30,
  maxDepth = 7,
  minSamplesLeaf = 5
): TrainedClassifierResult {
  const t0 = performance.now();
  const rng = createRng(seed + 303);
  const n = XTrain.length;
  const p = XTrain[0]?.length ?? 0;
  const maxFeatures = Math.max(1, Math.round(Math.sqrt(p)));
  const importances = new Float64Array(p);

  // Subsample bootstrap size to keep large datasets snappy while maintaining ensemble variance
  const bootstrapSize = Math.min(n, 1100);
  const trees: ClassTreeNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    const bootIndices = new Array<number>(bootstrapSize);
    for (let i = 0; i < bootstrapSize; i++) {
      bootIndices[i] = Math.floor(rng() * n);
    }
    trees.push(
      buildClassificationTree(
        XTrain,
        yTrain,
        sampleWeights,
        bootIndices,
        0,
        maxDepth,
        minSamplesLeaf,
        maxFeatures,
        p,
        rng,
        importances
      )
    );
  }

  const testProbabilities = XTest.map((row) => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) {
      sum += predictClassificationTree(trees[t], row);
    }
    return sum / trees.length;
  });

  let maxImp = 1e-9;
  for (let j = 0; j < p; j++) maxImp = Math.max(maxImp, importances[j]);
  const featureImportances: FeatureImportance[] = featureNames
    .map((feature, j) => ({
      feature,
      importance: importances[j] / maxImp,
    }))
    .sort((a, b) => b.importance - a.importance);

  return {
    modelId: 'random_forest',
    name: 'Random Forest Classifier',
    shortName: 'Random Forest',
    family: 'Bagged Decision Tree Ensemble',
    description:
      'Non-linear ensemble of 30 CART decision trees capturing feature interactions using weighted Gini impurity and √p feature subsampling.',
    hyperparameters: `30 trees · max_depth=${maxDepth} · min_leaf=${minSamplesLeaf} · max_features=${maxFeatures}`,
    color: '#059669',
    testProbabilities,
    trainDurationMs: performance.now() - t0,
    featureImportances,
  };
}

// ---------- Regression Tree for Gradient Boosted Decision Trees ----------

interface RegTreeNode {
  leafVal?: number;
  featureIdx?: number;
  threshold?: number;
  left?: RegTreeNode;
  right?: RegTreeNode;
}

function buildRegressionTree(
  X: number[][],
  residuals: number[],
  hessians: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  numFeatures: number,
  importancesOut: Float64Array
): RegTreeNode {
  let sumG = 0;
  let sumH = 0;
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    sumG += residuals[idx];
    sumH += hessians[idx];
  }
  const l2Reg = 1.0;
  const leafEstimate = sumG / (sumH + l2Reg);

  if (depth >= maxDepth || indices.length < minSamplesLeaf * 2) {
    return { leafVal: Math.max(-4, Math.min(4, leafEstimate)) };
  }

  const parentScore = (sumG * sumG) / (sumH + l2Reg);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (let featIdx = 0; featIdx < numFeatures; featIdx++) {
    const sorted = indices.slice().sort((a, b) => X[a][featIdx] - X[b][featIdx]);
    let leftG = 0;
    let leftH = 0;

    for (let s = 0; s < sorted.length - 1; s++) {
      const idx = sorted[s];
      const nextIdx = sorted[s + 1];
      leftG += residuals[idx];
      leftH += hessians[idx];

      if (s + 1 < minSamplesLeaf || sorted.length - (s + 1) < minSamplesLeaf) continue;
      const valA = X[idx][featIdx];
      const valB = X[nextIdx][featIdx];
      if (valB - valA <= 1e-9) continue;

      const rightG = sumG - leftG;
      const rightH = sumH - leftH;

      const gain =
        (leftG * leftG) / (leftH + l2Reg) +
        (rightG * rightG) / (rightH + l2Reg) -
        parentScore;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = featIdx;
        bestThreshold = 0.5 * (valA + valB);
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-6) {
    return { leafVal: Math.max(-4, Math.min(4, leafEstimate)) };
  }

  importancesOut[bestFeature] += bestGain;

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (let k = 0; k < indices.length; k++) {
    const idx = indices[k];
    if (X[idx][bestFeature] <= bestThreshold) leftIndices.push(idx);
    else rightIndices.push(idx);
  }

  if (leftIndices.length < minSamplesLeaf || rightIndices.length < minSamplesLeaf) {
    return { leafVal: Math.max(-4, Math.min(4, leafEstimate)) };
  }

  return {
    featureIdx: bestFeature,
    threshold: bestThreshold,
    left: buildRegressionTree(
      X,
      residuals,
      hessians,
      leftIndices,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      numFeatures,
      importancesOut
    ),
    right: buildRegressionTree(
      X,
      residuals,
      hessians,
      rightIndices,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      numFeatures,
      importancesOut
    ),
  };
}

function predictRegTree(node: RegTreeNode, row: number[]): number {
  let curr = node;
  while (curr.leafVal === undefined) {
    curr = row[curr.featureIdx!] <= curr.threshold! ? curr.left! : curr.right!;
  }
  return curr.leafVal;
}

/**
 * 3. Gradient Boosted Decision Trees (Binomial Deviance / XGBoost-style second-order Newton step)
 * supporting per-sample weights for imbalanced datasets.
 */
export function trainGradientBoosting(
  XTrain: number[][],
  yTrain: number[],
  sampleWeights: number[],
  XTest: number[][],
  featureNames: string[],
  seed: number,
  nEstimators = 32,
  learningRate = 0.14,
  maxDepth = 3
): TrainedClassifierResult {
  const t0 = performance.now();
  const rng = createRng(seed + 707);
  const n = XTrain.length;
  const p = XTrain[0]?.length ?? 0;
  const importances = new Float64Array(p);

  let wPos = 0;
  let wNeg = 0;
  for (let i = 0; i < n; i++) {
    if (yTrain[i] === 1) wPos += sampleWeights[i];
    else wNeg += sampleWeights[i];
  }
  const baseLogOdds = Math.log(Math.max(1e-6, wPos) / Math.max(1e-6, wNeg));
  const rawPreds = new Float64Array(n).fill(baseLogOdds);

  const residuals = new Array<number>(n);
  const hessians = new Array<number>(n);
  const trees: RegTreeNode[] = [];

  // Subsample per boosting round for stochastic GBDT regularization & speed
  const subsampleSize = Math.min(n, Math.max(200, Math.round(n * 0.75)), 1100);
  const allIdx = new Array<number>(n);
  for (let i = 0; i < n; i++) allIdx[i] = i;

  for (let m = 0; m < nEstimators; m++) {
    for (let i = 0; i < n; i++) {
      const prob = clampProb(sigmoid(rawPreds[i]));
      const w = sampleWeights[i];
      residuals[i] = w * (yTrain[i] - prob);
      hessians[i] = w * prob * (1 - prob);
    }

    // Partial Fisher-Yates for stochastic subsample
    const subIndices = allIdx.slice();
    for (let i = 0; i < subsampleSize; i++) {
      const j = i + Math.floor(rng() * (n - i));
      const tmp = subIndices[i];
      subIndices[i] = subIndices[j];
      subIndices[j] = tmp;
    }
    const activeIndices = subIndices.slice(0, subsampleSize);

    const tree = buildRegressionTree(
      XTrain,
      residuals,
      hessians,
      activeIndices,
      0,
      maxDepth,
      8,
      p,
      importances
    );
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      rawPreds[i] += learningRate * predictRegTree(tree, XTrain[i]);
    }
  }

  const testProbabilities = XTest.map((row) => {
    let raw = baseLogOdds;
    for (let m = 0; m < trees.length; m++) {
      raw += learningRate * predictRegTree(trees[m], row);
    }
    return sigmoid(raw);
  });

  let maxImp = 1e-9;
  for (let j = 0; j < p; j++) maxImp = Math.max(maxImp, importances[j]);
  const featureImportances: FeatureImportance[] = featureNames
    .map((feature, j) => ({
      feature,
      importance: importances[j] / maxImp,
    }))
    .sort((a, b) => b.importance - a.importance);

  return {
    modelId: 'gradient_boosting',
    name: 'Gradient Boosted Trees',
    shortName: 'Gradient Boost',
    family: 'Stagewise Additive Boosting',
    description:
      'Sequential 2nd-order Newton boosting of depth-3 regression trees minimizing weighted binomial log-loss.',
    hyperparameters: `${nEstimators} trees · depth=${maxDepth} · lr=${learningRate} · subsample=0.8`,
    color: '#D97706',
    testProbabilities,
    trainDurationMs: performance.now() - t0,
    featureImportances,
  };
}
