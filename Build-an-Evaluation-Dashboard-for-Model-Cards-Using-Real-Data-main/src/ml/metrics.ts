export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface PrPoint {
  recall: number;
  precision: number;
  threshold: number;
}

export interface ConfusionCounts {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface ThresholdMetrics {
  threshold: number;
  confusion: ConfusionCounts;
  precision: number;
  recall: number;
  specificity: number;
  f1: number;
  accuracy: number;
  balancedAccuracy: number;
  mcc: number;
  fpr: number;
  predictedPositiveRate: number;
  expectedCost: number;
  costPerCase: number;
  naiveBaselineCost: number;
  netSavingsVsNaive: number;
}

export interface ThresholdSweepPoint {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface ModelEvaluationCurveData {
  rocCurve: RocPoint[];
  rocAuc: number;
  prCurve: PrPoint[];
  prAuc: number;
  bestF1Threshold: number;
  bestF1Score: number;
  minCostThreshold: number;
  sweep: ThresholdSweepPoint[];
}

export function computeThresholdMetrics(
  yTrue: number[],
  yProb: number[],
  threshold: number,
  costFP: number,
  costFN: number
): ThresholdMetrics {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let actualPos = 0;

  for (let i = 0; i < yTrue.length; i++) {
    const actual = yTrue[i];
    if (actual === 1) actualPos++;
    const pred = yProb[i] >= threshold ? 1 : 0;
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 0) tn++;
    else fn++;
  }

  const total = Math.max(1, yTrue.length);
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const accuracy = (tp + tn) / total;
  const balancedAccuracy = 0.5 * (recall + specificity);
  const fpr = 1 - specificity;

  const mccDenom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
  const mcc = mccDenom > 0 ? (tp * tn - fp * fn) / mccDenom : 0;

  const expectedCost = fp * costFP + fn * costFN;
  const naiveCostAllNegative = actualPos * costFN;
  const naiveCostAllPositive = (total - actualPos) * costFP;
  const naiveBaselineCost = Math.min(naiveCostAllNegative, naiveCostAllPositive);

  return {
    threshold,
    confusion: { tp, fp, tn, fn },
    precision,
    recall,
    specificity,
    f1,
    accuracy,
    balancedAccuracy,
    mcc,
    fpr,
    predictedPositiveRate: (tp + fp) / total,
    expectedCost,
    costPerCase: expectedCost / total,
    naiveBaselineCost,
    netSavingsVsNaive: naiveBaselineCost - expectedCost,
  };
}

export function computeCurveData(
  yTrue: number[],
  yProb: number[],
  costFP: number,
  costFN: number
): ModelEvaluationCurveData {
  const n = yTrue.length;
  const totalPos = yTrue.reduce((acc, v) => acc + (v === 1 ? 1 : 0), 0);
  const totalNeg = n - totalPos;

  // Sort samples by predicted probability descending
  const pairs = yTrue
    .map((label, idx) => ({ label, prob: yProb[idx] }))
    .sort((a, b) => b.prob - a.prob);

  const rocCurve: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1.0 }];
  const prCurve: PrPoint[] = [{ recall: 0, precision: 1, threshold: 1.0 }];

  let tp = 0;
  let fp = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].label === 1) tp++;
    else fp++;

    // Emit point only at threshold boundaries (ties grouped together)
    const isLast = i === pairs.length - 1;
    const nextDiffers = !isLast && Math.abs(pairs[i].prob - pairs[i + 1].prob) > 1e-12;

    if (isLast || nextDiffers) {
      const tpr = totalPos > 0 ? tp / totalPos : 0;
      const fpr = totalNeg > 0 ? fp / totalNeg : 0;
      const precision = tp + fp > 0 ? tp / (tp + fp) : 1;

      rocCurve.push({ fpr, tpr, threshold: pairs[i].prob });
      prCurve.push({ recall: tpr, precision, threshold: pairs[i].prob });
    }
  }

  // Ensure endpoints
  const lastRoc = rocCurve[rocCurve.length - 1];
  if (lastRoc.fpr < 1 || lastRoc.tpr < 1) {
    rocCurve.push({ fpr: 1, tpr: 1, threshold: 0 });
  }

  // Trapezoidal ROC-AUC
  let rocAuc = 0;
  for (let i = 1; i < rocCurve.length; i++) {
    const dx = rocCurve[i].fpr - rocCurve[i - 1].fpr;
    const avgY = 0.5 * (rocCurve[i].tpr + rocCurve[i - 1].tpr);
    rocAuc += dx * avgY;
  }

  // Step-wise Average Precision (PR-AUC) matching sklearn average_precision_score
  let prAuc = 0;
  for (let i = 1; i < prCurve.length; i++) {
    const dr = prCurve[i].recall - prCurve[i - 1].recall;
    prAuc += dr * prCurve[i].precision;
  }

  // Downsample curve points to <= 120 points for crisp, fast SVG rendering
  const thinCurve = <T,>(pts: T[], maxPts = 120): T[] => {
    if (pts.length <= maxPts) return pts;
    const out: T[] = [pts[0]];
    const step = (pts.length - 1) / (maxPts - 1);
    for (let k = 1; k < maxPts - 1; k++) {
      out.push(pts[Math.round(k * step)]);
    }
    out.push(pts[pts.length - 1]);
    return out;
  };

  // Sweep thresholds 0.05..0.95 for optimal F1, min-cost, and sweep chart
  let bestF1Score = -1;
  let bestF1Threshold = 0.5;
  let minCost = Infinity;
  let minCostThreshold = 0.5;
  const sweep: ThresholdSweepPoint[] = [];

  for (let step = 5; step <= 95; step += 2) {
    const t = step / 100;
    const m = computeThresholdMetrics(yTrue, yProb, t, costFP, costFN);
    sweep.push({
      threshold: t,
      precision: m.precision,
      recall: m.recall,
      f1: m.f1,
    });
    if (m.f1 > bestF1Score) {
      bestF1Score = m.f1;
      bestF1Threshold = t;
    }
    if (m.expectedCost < minCost) {
      minCost = m.expectedCost;
      minCostThreshold = t;
    }
  }

  return {
    rocCurve: thinCurve(rocCurve),
    rocAuc,
    prCurve: thinCurve(prCurve),
    prAuc,
    bestF1Threshold,
    bestF1Score,
    minCostThreshold,
    sweep,
  };
}
