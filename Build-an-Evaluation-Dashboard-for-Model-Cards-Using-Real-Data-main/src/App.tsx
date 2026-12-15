import { useEffect, useRef, useState } from 'react';
import { ComparisonAndAnalysis } from './components/ComparisonAndAnalysis';
import { ConfusionMatrixSection } from './components/ConfusionMatrixSection';
import { ControlSidebar } from './components/ControlSidebar';
import { CurvePlots } from './components/CurvePlots';
import { DatasetOverview } from './components/DatasetOverview';
import { ModelCardsSection } from './components/ModelCardsSection';
import { TopBar } from './components/TopBar';
import { DATASETS, DatasetId } from './data/catalog';
import { ModelId } from './ml/classifiers';
import { ImbalanceStrategy } from './ml/imbalance';
import { computeThresholdMetrics } from './ml/metrics';
import { ExperimentRunResult, runEvaluationPipeline } from './ml/pipeline';
import type { WorkerRequest, WorkerResponse } from './ml/worker';

export default function App() {
  const [datasetId, setDatasetId] = useState<DatasetId>('bank');
  const [strategy, setStrategy] = useState<ImbalanceStrategy>('class_weight');
  const [testRatio, setTestRatio] = useState<number>(0.2);
  const [seed, setSeed] = useState<number>(42);
  const [threshold, setThreshold] = useState<number>(0.5);
  const [costFP, setCostFP] = useState<number>(DATASETS.bank.defaultCostFP);
  const [costFN, setCostFN] = useState<number>(DATASETS.bank.defaultCostFN);
  const [selectedModelId, setSelectedModelId] = useState<ModelId>('gradient_boosting');
  const [mobileMenuOpen, setMobileMenuOpen] = useState<boolean>(false);

  // Run initial evaluation synchronously for German or Bank?
  // Wait: running Blood Transfusion or Bank synchronously once on mount takes ~0.7s,
  // or we can compute initial state lazily and use Web Worker for updates.
  const [experiment, setExperiment] = useState<ExperimentRunResult>(() =>
    runEvaluationPipeline(
      DATASETS.bank,
      'class_weight',
      0.2,
      42,
      DATASETS.bank.defaultCostFP,
      DATASETS.bank.defaultCostFN
    )
  );
  const [isTraining, setIsTraining] = useState<boolean>(false);

  const workerRef = useRef<Worker | null>(null);
  const requestIdRef = useRef<number>(0);
  const isFirstRenderRef = useRef<boolean>(true);

  useEffect(() => {
    try {
      const w = new Worker(new URL('./ml/worker.ts', import.meta.url), { type: 'module' });
      workerRef.current = w;
      w.onmessage = (event: MessageEvent<WorkerResponse>) => {
        if (event.data.requestId === requestIdRef.current) {
          setExperiment(event.data.result);
          setIsTraining(false);
        }
      };
      return () => {
        w.terminate();
        workerRef.current = null;
      };
    } catch {
      workerRef.current = null;
      return undefined;
    }
  }, []);

  // Re-run training whenever dataset, strategy, testRatio, or seed changes
  useEffect(() => {
    if (isFirstRenderRef.current) {
      isFirstRenderRef.current = false;
      return;
    }

    const reqId = ++requestIdRef.current;
    setIsTraining(true);

    if (workerRef.current) {
      const payload: WorkerRequest = {
        requestId: reqId,
        datasetId,
        strategy,
        testRatio,
        seed,
        costFP,
        costFN,
      };
      workerRef.current.postMessage(payload);
    } else {
      const timer = window.setTimeout(() => {
        if (requestIdRef.current === reqId) {
          const ds = DATASETS[datasetId];
          const res = runEvaluationPipeline(ds, strategy, testRatio, seed, costFP, costFN);
          setExperiment(res);
          setIsTraining(false);
        }
      }, 16);
      return () => window.clearTimeout(timer);
    }
  }, [datasetId, strategy, testRatio, seed]);

  const dataset = DATASETS[datasetId];

  const handleChangeDataset = (nextId: DatasetId) => {
    setDatasetId(nextId);
    const nextDs = DATASETS[nextId];
    setCostFP(nextDs.defaultCostFP);
    setCostFN(nextDs.defaultCostFN);
    setThreshold(0.5);
  };

  const handleApplyBestF1 = () => {
    const bestModel = [...experiment.models].sort(
      (a, b) => b.curves.bestF1Score - a.curves.bestF1Score
    )[0];
    if (bestModel) {
      setThreshold(Number(bestModel.curves.bestF1Threshold.toFixed(2)));
    }
  };

  const handleApplyMinCost = () => {
    let bestThreshold = 0.5;
    let lowestCost = Infinity;
    for (const m of experiment.models) {
      for (let step = 5; step <= 95; step += 1) {
        const t = step / 100;
        const tm = computeThresholdMetrics(
          experiment.split.yTest,
          m.classifier.testProbabilities,
          t,
          costFP,
          costFN
        );
        if (tm.expectedCost < lowestCost) {
          lowestCost = tm.expectedCost;
          bestThreshold = t;
        }
      }
    }
    setThreshold(Number(bestThreshold.toFixed(2)));
  };

  const handleExportCsv = () => {
    const headers = [
      'Dataset',
      'ImbalanceStrategy',
      'Threshold',
      'Model',
      'ROC_AUC',
      'PR_AUC',
      'F1_Score',
      'Precision',
      'Recall',
      'Specificity',
      'Balanced_Accuracy',
      'Accuracy',
      'MCC',
      'TP',
      'FP',
      'TN',
      'FN',
      'Expected_Cost',
      'Net_Savings_vs_Naive',
    ];
    const rows = experiment.models.map((m) => {
      const tm = computeThresholdMetrics(
        experiment.split.yTest,
        m.classifier.testProbabilities,
        threshold,
        costFP,
        costFN
      );
      return [
        `"${dataset.name}"`,
        strategy,
        threshold.toFixed(2),
        `"${m.classifier.name}"`,
        m.curves.rocAuc.toFixed(4),
        m.curves.prAuc.toFixed(4),
        tm.f1.toFixed(4),
        tm.precision.toFixed(4),
        tm.recall.toFixed(4),
        tm.specificity.toFixed(4),
        tm.balancedAccuracy.toFixed(4),
        tm.accuracy.toFixed(4),
        tm.mcc.toFixed(4),
        tm.confusion.tp,
        tm.confusion.fp,
        tm.confusion.tn,
        tm.confusion.fn,
        tm.expectedCost,
        tm.netSavingsVsNaive,
      ].join(',');
    });

    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `modeleval-${datasetId}-${strategy}-t${threshold.toFixed(2)}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      <TopBar
        onExportCsv={handleExportCsv}
        onToggleMobileMenu={() => setMobileMenuOpen((prev) => !prev)}
      />

      <div className="flex flex-1">
        <ControlSidebar
          datasetId={datasetId}
          onChangeDataset={handleChangeDataset}
          strategy={strategy}
          onChangeStrategy={setStrategy}
          threshold={threshold}
          onChangeThreshold={setThreshold}
          onApplyBestF1Threshold={handleApplyBestF1}
          onApplyMinCostThreshold={handleApplyMinCost}
          testRatio={testRatio}
          onChangeTestRatio={setTestRatio}
          onResampleSeed={() => setSeed((s) => s + 17)}
          costFP={costFP}
          costFN={costFN}
          onChangeCostFP={setCostFP}
          onChangeCostFN={setCostFN}
          isTraining={isTraining}
          mobileOpen={mobileMenuOpen}
          onCloseMobile={() => setMobileMenuOpen(false)}
        />

        <main className="flex-1 min-w-0 px-4 sm:px-6 lg:px-8 py-7 max-w-[1220px] mx-auto space-y-10">
          {isTraining && (
            <div
              role="status"
              className="px-4 py-2.5 bg-white border border-blue-200 rounded-lg text-xs font-medium text-blue-900 flex items-center justify-between"
            >
              <span>
                Training Logistic Regression, Random Forest, and Gradient Boosted Trees on{' '}
                {dataset.shortName}...
              </span>
              <span className="font-mono text-blue-700">Running stratified fit</span>
            </div>
          )}

          <div className={isTraining ? 'opacity-65 transition-opacity duration-150 space-y-10' : 'space-y-10'}>
            <DatasetOverview dataset={dataset} experiment={experiment} />

            <ModelCardsSection
              dataset={dataset}
              experiment={experiment}
              threshold={threshold}
              costFP={costFP}
              costFN={costFN}
              selectedModelId={selectedModelId}
              onSelectModelForMatrix={setSelectedModelId}
            />

            <CurvePlots
              dataset={dataset}
              experiment={experiment}
              threshold={threshold}
              costFP={costFP}
              costFN={costFN}
            />

            <ConfusionMatrixSection
              dataset={dataset}
              experiment={experiment}
              threshold={threshold}
              costFP={costFP}
              costFN={costFN}
              selectedModelId={selectedModelId}
              onSelectModel={setSelectedModelId}
            />

            <ComparisonAndAnalysis
              dataset={dataset}
              experiment={experiment}
              threshold={threshold}
              costFP={costFP}
              costFN={costFN}
            />
          </div>

          <footer className="pt-6 pb-4 border-t border-slate-200 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
            <span>
              ModelEval · Real-World Imbalanced Classification Evaluation
            </span>
            <span>
              Datasets: UCI Bank Marketing, UCI Statlog German Credit, UCI Blood Transfusion
            </span>
          </footer>
        </main>
      </div>
    </div>
  );
}
