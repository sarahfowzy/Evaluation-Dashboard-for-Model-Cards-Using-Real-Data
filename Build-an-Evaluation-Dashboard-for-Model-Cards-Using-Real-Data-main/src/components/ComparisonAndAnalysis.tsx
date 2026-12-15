import { ArrowUpDown } from 'lucide-react';
import { useState } from 'react';
import { DatasetDescriptor } from '../data/catalog';
import { computeThresholdMetrics } from '../ml/metrics';
import { ExperimentRunResult } from '../ml/pipeline';

interface ComparisonAndAnalysisProps {
  dataset: DatasetDescriptor;
  experiment: ExperimentRunResult;
  threshold: number;
  costFP: number;
  costFN: number;
}

type SortKey =
  | 'rocAuc'
  | 'prAuc'
  | 'f1'
  | 'precision'
  | 'recall'
  | 'specificity'
  | 'balancedAccuracy'
  | 'accuracy'
  | 'mcc'
  | 'expectedCost';

interface TableRow {
  id: string;
  name: string;
  color: string;
  isBaseline: boolean;
  rocAuc: number;
  prAuc: number;
  f1: number;
  precision: number;
  recall: number;
  specificity: number;
  balancedAccuracy: number;
  accuracy: number;
  mcc: number;
  expectedCost: number;
  netSavings: number;
  bestF1Threshold: number;
  minCostThreshold: number;
}

export function ComparisonAndAnalysis({
  dataset,
  experiment,
  threshold,
  costFP,
  costFN,
}: ComparisonAndAnalysisProps) {
  const [sortKey, setSortKey] = useState<SortKey>('rocAuc');
  const [sortAsc, setSortAsc] = useState<boolean>(false);

  const modelRows: TableRow[] = experiment.models.map((m) => {
    const tm = computeThresholdMetrics(
      experiment.split.yTest,
      m.classifier.testProbabilities,
      threshold,
      costFP,
      costFN
    );
    let minCostThreshold = m.curves.minCostThreshold;
    let lowestCost = Infinity;
    for (let step = 5; step <= 95; step += 2) {
      const t = step / 100;
      const c = computeThresholdMetrics(
        experiment.split.yTest,
        m.classifier.testProbabilities,
        t,
        costFP,
        costFN
      ).expectedCost;
      if (c < lowestCost) {
        lowestCost = c;
        minCostThreshold = t;
      }
    }

    return {
      id: m.classifier.modelId,
      name: m.classifier.name,
      color: m.classifier.color,
      isBaseline: false,
      rocAuc: m.curves.rocAuc,
      prAuc: m.curves.prAuc,
      f1: tm.f1,
      precision: tm.precision,
      recall: tm.recall,
      specificity: tm.specificity,
      balancedAccuracy: tm.balancedAccuracy,
      accuracy: tm.accuracy,
      mcc: tm.mcc,
      expectedCost: tm.expectedCost,
      netSavings: tm.netSavingsVsNaive,
      bestF1Threshold: m.curves.bestF1Threshold,
      minCostThreshold,
    };
  });

  // Naive Majority Baseline (predicts 0 for every sample)
  const testTotal = experiment.split.yTest.length;
  const testPos = experiment.split.testPositiveCount;
  const testNeg = experiment.split.testNegativeCount;
  const naiveAcc = testNeg / Math.max(1, testTotal);
  const naiveCost = testPos * costFN;

  const baselineRow: TableRow = {
    id: 'naive_majority',
    name: 'Naive Majority Baseline (Always Neg)',
    color: '#94A3B8',
    isBaseline: true,
    rocAuc: 0.5,
    prAuc: testPos / Math.max(1, testTotal),
    f1: 0,
    precision: 0,
    recall: 0,
    specificity: 1,
    balancedAccuracy: 0.5,
    accuracy: naiveAcc,
    mcc: 0,
    expectedCost: naiveCost,
    netSavings: 0,
    bestF1Threshold: 0.5,
    minCostThreshold: 0.5,
  };

  const sortedModels = [...modelRows].sort((a, b) => {
    const diff = a[sortKey] - b[sortKey];
    return sortAsc ? diff : -diff;
  });

  const allRows = [...sortedModels, baselineRow];

  const handleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc(!sortAsc);
    } else {
      setSortKey(key);
      // For expectedCost, lower is better so default ascending
      setSortAsc(key === 'expectedCost');
    }
  };

  // Determine best among trained models for each column
  const bestValues = {
    rocAuc: Math.max(...modelRows.map((r) => r.rocAuc)),
    prAuc: Math.max(...modelRows.map((r) => r.prAuc)),
    f1: Math.max(...modelRows.map((r) => r.f1)),
    precision: Math.max(...modelRows.map((r) => r.precision)),
    recall: Math.max(...modelRows.map((r) => r.recall)),
    balancedAccuracy: Math.max(...modelRows.map((r) => r.balancedAccuracy)),
    mcc: Math.max(...modelRows.map((r) => r.mcc)),
    expectedCost: Math.min(...modelRows.map((r) => r.expectedCost)),
  };

  // Derive executive recommendation dynamically from live numbers
  const topRocModel = [...modelRows].sort((a, b) => b.rocAuc - a.rocAuc)[0];
  const topF1Model = [...modelRows].sort((a, b) => b.f1 - a.f1)[0];
  const lowestCostModel = [...modelRows].sort((a, b) => a.expectedCost - b.expectedCost)[0];
  const topPrModel = [...modelRows].sort((a, b) => b.prAuc - a.prAuc)[0];
  const costRatio = costFN / Math.max(1, costFP);

  const columns: Array<{ key: SortKey; label: string }> = [
    { key: 'rocAuc', label: 'ROC-AUC' },
    { key: 'prAuc', label: 'PR-AUC' },
    { key: 'f1', label: 'F1-Score' },
    { key: 'precision', label: 'Precision' },
    { key: 'recall', label: 'Recall' },
    { key: 'balancedAccuracy', label: 'Bal. Acc.' },
    { key: 'accuracy', label: 'Accuracy' },
    { key: 'mcc', label: 'MCC' },
    { key: 'expectedCost', label: 'Error Cost' },
  ];

  return (
    <>
      {/* Section 5: Metrics Comparison Table */}
      <section id="comparison" className="scroll-mt-20">
        <div className="mb-4">
          <h2 className="font-display text-xl font-bold text-slate-900">
            Metrics Comparison Table
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Click any metric header to sort classifiers. Baseline row illustrates why accuracy alone
            masks minority-class failure.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50/70 text-slate-600">
                  <th className="py-3 px-4 font-semibold whitespace-nowrap">Classifier</th>
                  {columns.map((col) => {
                    const active = sortKey === col.key;
                    return (
                      <th key={col.key} className="py-3 px-3 font-semibold text-right whitespace-nowrap">
                        <button
                          type="button"
                          onClick={() => handleSort(col.key)}
                          className={`inline-flex items-center justify-end gap-1 hover:text-slate-900 transition-colors cursor-pointer ${
                            active ? 'text-slate-900' : 'text-slate-600'
                          }`}
                        >
                          <span>{col.label}</span>
                          <ArrowUpDown className="w-3 h-3 opacity-60" />
                        </button>
                      </th>
                    );
                  })}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {allRows.map((row) => {
                  const isBest = (val: number, best: number) =>
                    !row.isBaseline && Math.abs(val - best) < 1e-4;

                  return (
                    <tr
                      key={row.id}
                      className={`h-11 transition-colors ${
                        row.isBaseline
                          ? 'bg-slate-50/80 text-slate-500'
                          : 'hover:bg-slate-50 text-slate-800'
                      }`}
                    >
                      <td className="py-2.5 px-4 font-medium whitespace-nowrap">
                        <div className="flex items-center gap-2.5">
                          <span
                            className="w-3 h-1 rounded-xs shrink-0"
                            style={{ backgroundColor: row.color }}
                            aria-hidden="true"
                          />
                          <span className={row.isBaseline ? 'italic' : 'text-slate-900 font-semibold'}>
                            {row.name}
                          </span>
                        </div>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        <span className={isBest(row.rocAuc, bestValues.rocAuc) ? 'font-bold text-blue-700' : ''}>
                          {row.rocAuc.toFixed(3)}
                        </span>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        <span className={isBest(row.prAuc, bestValues.prAuc) ? 'font-bold text-blue-700' : ''}>
                          {row.prAuc.toFixed(3)}
                        </span>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        <span className={isBest(row.f1, bestValues.f1) ? 'font-bold text-blue-700' : ''}>
                          {row.f1.toFixed(3)}
                        </span>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        <span className={isBest(row.precision, bestValues.precision) ? 'font-bold text-slate-900' : ''}>
                          {(row.precision * 100).toFixed(1)}%
                        </span>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        <span className={isBest(row.recall, bestValues.recall) ? 'font-bold text-slate-900' : ''}>
                          {(row.recall * 100).toFixed(1)}%
                        </span>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        <span
                          className={
                            isBest(row.balancedAccuracy, bestValues.balancedAccuracy)
                              ? 'font-bold text-slate-900'
                              : ''
                          }
                        >
                          {(row.balancedAccuracy * 100).toFixed(1)}%
                        </span>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        {(row.accuracy * 100).toFixed(1)}%
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                        <span className={isBest(row.mcc, bestValues.mcc) ? 'font-bold text-slate-900' : ''}>
                          {row.mcc.toFixed(3)}
                        </span>
                      </td>

                      <td className="py-2.5 px-3 text-right font-mono tabular-nums whitespace-nowrap">
                        <span
                          className={
                            isBest(row.expectedCost, bestValues.expectedCost)
                              ? 'font-bold text-emerald-700'
                              : ''
                          }
                        >
                          {dataset.costUnitLabel}
                          {row.expectedCost.toLocaleString()}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Section 6: Stakeholder Model Selection Analysis */}
      <section id="analysis" className="scroll-mt-20">
        <div className="mb-4">
          <h2 className="font-display text-xl font-bold text-slate-900">
            Model Selection & Trade-Off Analysis
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Decision rationale synthesized from live test-fold performance and current cost weights.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-6 space-y-5 text-sm leading-relaxed text-slate-700">
          <div className="grid md:grid-cols-3 gap-6 pb-5 border-b border-slate-100">
            <div>
              <div className="text-xs text-slate-500">Highest Ranking Quality (ROC-AUC)</div>
              <div className="mt-1 font-display text-base font-bold text-slate-900">
                {topRocModel.name}
              </div>
              <div className="mt-0.5 text-xs font-mono text-slate-600 tabular-nums">
                ROC-AUC {topRocModel.rocAuc.toFixed(3)} · PR-AUC {topRocModel.prAuc.toFixed(3)}
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Best Precision–Recall Balance (F1)</div>
              <div className="mt-1 font-display text-base font-bold text-slate-900">
                {topF1Model.name}
              </div>
              <div className="mt-0.5 text-xs font-mono text-slate-600 tabular-nums">
                F1 {topF1Model.f1.toFixed(3)} (Prec {(topF1Model.precision * 100).toFixed(1)}% / Rec{' '}
                {(topF1Model.recall * 100).toFixed(1)}%)
              </div>
            </div>

            <div>
              <div className="text-xs text-slate-500">Lowest Business Error Cost</div>
              <div className="mt-1 font-display text-base font-bold text-emerald-800">
                {lowestCostModel.name}
              </div>
              <div className="mt-0.5 text-xs font-mono text-emerald-700 tabular-nums">
                {dataset.costUnitLabel}
                {lowestCostModel.expectedCost.toLocaleString()} total error (
                {lowestCostModel.netSavings >= 0 ? 'saves ' : 'adds '}
                {dataset.costUnitLabel}
                {Math.abs(Math.round(lowestCostModel.netSavings)).toLocaleString()} vs. naive)
              </div>
            </div>
          </div>

          <div className="grid md:grid-cols-2 gap-6">
            <div>
              <h3 className="font-display text-sm font-bold text-slate-900 mb-2">
                1. Why Accuracy Fails & Impact of Imbalance Handling
              </h3>
              <p className="text-slate-600">
                On <strong>{dataset.shortName}</strong>, a naive classifier predicting only the
                majority class achieves{' '}
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {(naiveAcc * 100).toFixed(1)}%
                </span>{' '}
                raw accuracy while missing 100% of positive cases (Recall = 0.00, MCC = 0.000) and
                incurring{' '}
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {dataset.costUnitLabel}
                  {naiveCost.toLocaleString()}
                </span>{' '}
                in missed-detection losses.{' '}
                {experiment.strategy === 'none' ? (
                  <>
                    With <strong>Unweighted (None)</strong> training active, notice how standard
                    0.50 cutoffs compress Recall on minority predictions—switching to{' '}
                    <strong>Balanced Weights</strong> or <strong>SMOTE</strong> in the control panel
                    immediately shifts model posteriors toward minority sensitivity.
                  </>
                ) : experiment.strategy === 'class_weight' ? (
                  <>
                    With <strong>Balanced Class Weights</strong> enabled, minority errors are
                    penalized{' '}
                    <span className="font-mono tabular-nums">
                      {(
                        experiment.balancedTrain.positiveWeight /
                        Math.max(0.01, experiment.balancedTrain.negativeWeight)
                      ).toFixed(1)}
                      ×
                    </span>{' '}
                    more heavily during optimization, lifting Balanced Accuracy to{' '}
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {(topF1Model.balancedAccuracy * 100).toFixed(1)}%
                    </span>{' '}
                    without synthesizing artificial test points.
                  </>
                ) : (
                  <>
                    With <strong>SMOTE Oversampling</strong> enabled,{' '}
                    <span className="font-mono tabular-nums">
                      {experiment.balancedTrain.syntheticSamplesAdded.toLocaleString()}
                    </span>{' '}
                    synthetic minority neighbors balanced the training fold, boosting{' '}
                    {topF1Model.name} Recall to{' '}
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {(topF1Model.recall * 100).toFixed(1)}%
                    </span>
                    .
                  </>
                )}
              </p>
            </div>

            <div>
              <h3 className="font-display text-sm font-bold text-slate-900 mb-2">
                2. Recommended Model for Stakeholder Deployment
              </h3>
              <p className="text-slate-600">
                Given your asymmetric cost ratio of{' '}
                <span className="font-mono tabular-nums font-medium text-slate-900">
                  {costRatio.toFixed(1)}:1
                </span>{' '}
                ({dataset.costUnitLabel}
                {costFN} per missed positive vs. {dataset.costUnitLabel}
                {costFP} per false alarm), <strong>{lowestCostModel.name}</strong> delivers the
                strongest financial outcome at{' '}
                <span className="font-mono tabular-nums">τ = {threshold.toFixed(2)}</span>, saving{' '}
                <span className="font-mono tabular-nums font-medium text-emerald-700">
                  {dataset.costUnitLabel}
                  {Math.max(0, Math.round(lowestCostModel.netSavings)).toLocaleString()}
                </span>{' '}
                over doing nothing.{' '}
                {topRocModel.id !== lowestCostModel.id ? (
                  <>
                    Meanwhile, <strong>{topRocModel.name}</strong> achieves the highest overall
                    threshold-independent ranking score (ROC-AUC{' '}
                    <span className="font-mono tabular-nums">{topRocModel.rocAuc.toFixed(3)}</span>,
                    PR-AUC{' '}
                    <span className="font-mono tabular-nums">{topPrModel.prAuc.toFixed(3)}</span>)
                    and is recommended if you plan to calibrate its decision cutoff to{' '}
                    <span className="font-mono tabular-nums">
                      τ = {topRocModel.minCostThreshold.toFixed(2)}
                    </span>{' '}
                    using the &ldquo;Min Cost&rdquo; button.
                  </>
                ) : (
                  <>
                    Because <strong>{topRocModel.name}</strong> also leads in threshold-independent
                    discrimination (ROC-AUC{' '}
                    <span className="font-mono tabular-nums">{topRocModel.rocAuc.toFixed(3)}</span>
                    ), it is the preferred production candidate; stakeholders can fine-tune
                    Precision vs. Recall cleanly via threshold τ (optimal cost cutoff:{' '}
                    <span className="font-mono tabular-nums">
                      τ = {topRocModel.minCostThreshold.toFixed(2)}
                    </span>
                    ).
                  </>
                )}
              </p>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
