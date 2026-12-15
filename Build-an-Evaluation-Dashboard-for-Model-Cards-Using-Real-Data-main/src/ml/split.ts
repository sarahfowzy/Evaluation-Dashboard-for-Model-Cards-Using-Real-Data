export interface StratifiedSplitResult {
  XTrain: number[][];
  yTrain: number[];
  XTest: number[][];
  yTest: number[];
  trainPositiveCount: number;
  trainNegativeCount: number;
  testPositiveCount: number;
  testNegativeCount: number;
}

export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleInPlace<T>(arr: T[], rng: () => number): T[] {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    arr[i] = arr[j];
    arr[j] = tmp;
  }
  return arr;
}

/**
 * Performs a stratified train/test split and standardizes features
 * using mean and standard deviation estimated strictly from the training fold.
 */
export function stratifiedTrainTestSplit(
  X: number[][],
  y: number[],
  testRatio: number,
  seed: number
): StratifiedSplitResult {
  const rng = createRng(seed);
  const posIndices: number[] = [];
  const negIndices: number[] = [];

  for (let i = 0; i < y.length; i++) {
    if (y[i] === 1) posIndices.push(i);
    else negIndices.push(i);
  }

  shuffleInPlace(posIndices, rng);
  shuffleInPlace(negIndices, rng);

  const posTestCount = Math.max(1, Math.round(posIndices.length * testRatio));
  const negTestCount = Math.max(1, Math.round(negIndices.length * testRatio));

  const testIndices = [
    ...posIndices.slice(0, posTestCount),
    ...negIndices.slice(0, negTestCount),
  ];
  const trainIndices = [
    ...posIndices.slice(posTestCount),
    ...negIndices.slice(negTestCount),
  ];

  shuffleInPlace(trainIndices, rng);
  shuffleInPlace(testIndices, rng);

  const rawTrain = trainIndices.map((idx) => X[idx]);
  const yTrain = trainIndices.map((idx) => y[idx]);
  const rawTest = testIndices.map((idx) => X[idx]);
  const yTest = testIndices.map((idx) => y[idx]);

  // Fit StandardScaler strictly on rawTrain
  const numFeatures = rawTrain[0]?.length ?? 0;
  const means = new Array<number>(numFeatures).fill(0);
  const stds = new Array<number>(numFeatures).fill(1);

  for (let j = 0; j < numFeatures; j++) {
    let sum = 0;
    for (let i = 0; i < rawTrain.length; i++) {
      sum += rawTrain[i][j];
    }
    means[j] = sum / Math.max(1, rawTrain.length);

    let sqSum = 0;
    for (let i = 0; i < rawTrain.length; i++) {
      const diff = rawTrain[i][j] - means[j];
      sqSum += diff * diff;
    }
    const variance = sqSum / Math.max(1, rawTrain.length);
    stds[j] = variance > 1e-12 ? Math.sqrt(variance) : 1;
  }

  const transform = (rows: number[][]): number[][] =>
    rows.map((row) => row.map((val, j) => (val - means[j]) / stds[j]));

  const XTrain = transform(rawTrain);
  const XTest = transform(rawTest);

  return {
    XTrain,
    yTrain,
    XTest,
    yTest,
    trainPositiveCount: posIndices.length - posTestCount,
    trainNegativeCount: negIndices.length - negTestCount,
    testPositiveCount: posTestCount,
    testNegativeCount: negTestCount,
  };
}
