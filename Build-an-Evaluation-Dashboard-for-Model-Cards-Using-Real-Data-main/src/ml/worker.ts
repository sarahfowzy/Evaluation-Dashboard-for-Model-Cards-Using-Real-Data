import { DATASETS, DatasetId } from '../data/catalog';
import { ImbalanceStrategy } from './imbalance';
import { ExperimentRunResult, runEvaluationPipeline } from './pipeline';

export interface WorkerRequest {
  requestId: number;
  datasetId: DatasetId;
  strategy: ImbalanceStrategy;
  testRatio: number;
  seed: number;
  costFP: number;
  costFN: number;
}

export interface WorkerResponse {
  requestId: number;
  result: ExperimentRunResult;
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const { requestId, datasetId, strategy, testRatio, seed, costFP, costFN } = event.data;
  const dataset = DATASETS[datasetId];
  const result = runEvaluationPipeline(dataset, strategy, testRatio, seed, costFP, costFN);
  const response: WorkerResponse = { requestId, result };
  self.postMessage(response);
};
