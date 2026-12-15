import { DatasetDescriptor } from '../data/catalog';
import {
  TrainedClassifierResult,
  trainGradientBoosting,
  trainLogisticRegression,
  trainRandomForest,
} from './classifiers';
import { BalancedTrainingSet, ImbalanceStrategy, prepareImbalanceHandling } from './imbalance';
import { computeCurveData, ModelEvaluationCurveData } from './metrics';
import { StratifiedSplitResult, stratifiedTrainTestSplit } from './split';

export interface EvaluatedModelBundle {
  classifier: TrainedClassifierResult;
  curves: ModelEvaluationCurveData;
}

export interface ExperimentRunResult {
  datasetId: DatasetDescriptor['id'];
  strategy: ImbalanceStrategy;
  testRatio: number;
  seed: number;
  split: StratifiedSplitResult;
  balancedTrain: BalancedTrainingSet;
  models: EvaluatedModelBundle[];
  totalPipelineMs: number;
}

export function runEvaluationPipeline(
  dataset: DatasetDescriptor,
  strategy: ImbalanceStrategy,
  testRatio: number,
  seed: number,
  costFP: number,
  costFN: number
): ExperimentRunResult {
  const t0 = performance.now();
  const split = stratifiedTrainTestSplit(dataset.data.X, dataset.data.y, testRatio, seed);
  const balancedTrain = prepareImbalanceHandling(split.XTrain, split.yTrain, strategy, seed);

  const lr = trainLogisticRegression(
    balancedTrain.X,
    balancedTrain.y,
    balancedTrain.sampleWeights,
    split.XTest,
    dataset.data.features
  );

  const rf = trainRandomForest(
    balancedTrain.X,
    balancedTrain.y,
    balancedTrain.sampleWeights,
    split.XTest,
    dataset.data.features,
    seed
  );

  const gb = trainGradientBoosting(
    balancedTrain.X,
    balancedTrain.y,
    balancedTrain.sampleWeights,
    split.XTest,
    dataset.data.features,
    seed
  );

  const classifiers = [lr, rf, gb];
  const models: EvaluatedModelBundle[] = classifiers.map((classifier) => ({
    classifier,
    curves: computeCurveData(split.yTest, classifier.testProbabilities, costFP, costFN),
  }));

  return {
    datasetId: dataset.id,
    strategy,
    testRatio,
    seed,
    split,
    balancedTrain,
    models,
    totalPipelineMs: performance.now() - t0,
  };
}
