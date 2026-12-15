import { DatasetDescriptor } from '../data/catalog';
import { ExperimentRunResult } from '../ml/pipeline';

interface DatasetOverviewProps {
  dataset: DatasetDescriptor;
  experiment: ExperimentRunResult;
}

export function DatasetOverview({ dataset, experiment }: DatasetOverviewProps) {
  const posPct = (dataset.positiveRate * 100).toFixed(1);
  const negPct = ((1 - dataset.positiveRate) * 100).toFixed(1);
  const naiveAccuracy = (1 - dataset.positiveRate) * 100;

  const trainTotal = experiment.split.yTrain.length;
  const testTotal = experiment.split.yTest.length;

  const strategySummary =
    experiment.strategy === 'none'
      ? `Unweighted training preserves the raw ${posPct}% minority share (${experiment.balancedTrain.effectivePositiveCount} positive vs ${experiment.balancedTrain.effectiveNegativeCount} negative training samples).`
      : experiment.strategy === 'class_weight'
        ? `Balanced class weights apply w₁ = ${experiment.balancedTrain.positiveWeight.toFixed(2)}× to minority errors and w₀ = ${experiment.balancedTrain.negativeWeight.toFixed(2)}× to majority errors during training, while evaluating strictly on the untouched ${testTotal}-sample test fold.`
        : `SMOTE synthesized ${experiment.balancedTrain.syntheticSamplesAdded.toLocaleString()} minority-class samples in standardized training space (raising training positives from ${experiment.split.trainPositiveCount} to ${experiment.balancedTrain.effectivePositiveCount}) with zero leakage into the ${testTotal}-sample test fold.`;

  return (
    <section id="overview" className="scroll-mt-20">
      <div className="flex flex-col gap-2 mb-6">
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-slate-500">
          <span>{dataset.domain}</span>
          <span aria-hidden="true">·</span>
          <span>{dataset.source}</span>
          <span aria-hidden="true">·</span>
          <span className="font-mono tabular-nums">
            {dataset.totalRows.toLocaleString()} records / {dataset.featureCount} features
          </span>
        </div>
        <h1 className="font-display text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 text-balance">
          {dataset.name}
        </h1>
      </div>

      <div className="bg-white border border-slate-200 rounded-xl p-6">
        {/* Top summary KPI strip */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-6 pb-6 border-b border-slate-100">
          <div>
            <div className="text-xs text-slate-500">Minority Prevalence</div>
            <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {posPct}%
            </div>
            <div className="mt-0.5 text-xs text-slate-500 font-mono tabular-nums">
              {dataset.positiveCount.toLocaleString()} {dataset.positiveLabel}
            </div>
          </div>

          <div>
            <div className="text-xs text-slate-500">Imbalance Ratio</div>
            <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {dataset.imbalanceRatio}
            </div>
            <div className="mt-0.5 text-xs text-slate-500 font-mono tabular-nums">
              {dataset.negativeCount.toLocaleString()} Majority cases
            </div>
          </div>

          <div>
            <div className="text-xs text-slate-500">Naive Accuracy Trap</div>
            <div className="mt-1 font-mono text-2xl font-semibold text-amber-700 tabular-nums">
              {naiveAccuracy.toFixed(1)}%
            </div>
            <div className="mt-0.5 text-xs text-slate-500">
              All-negative dummy gets 0.00 Recall
            </div>
          </div>

          <div>
            <div className="text-xs text-slate-500">Stratified Evaluation Fold</div>
            <div className="mt-1 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
              {testTotal.toLocaleString()}
            </div>
            <div className="mt-0.5 text-xs text-slate-500 font-mono tabular-nums">
              {trainTotal.toLocaleString()} train · {experiment.split.testPositiveCount} test pos
            </div>
          </div>
        </div>

        {/* Visual Class Imbalance Distribution Bar */}
        <div className="py-5 border-b border-slate-100">
          <div className="flex items-center justify-between text-xs mb-2">
            <span className="font-medium text-slate-700">
              Target Class Distribution
            </span>
            <span className="font-mono text-slate-500 tabular-nums">
              {dataset.negativeLabel} ({negPct}%) vs. {dataset.positiveLabel} ({posPct}%)
            </span>
          </div>
          <div className="h-3 w-full rounded-md overflow-hidden flex bg-slate-100">
            <div
              className="bg-slate-700 h-full transition-all duration-300"
              style={{ width: `${negPct}%` }}
              title={`${dataset.negativeLabel}: ${dataset.negativeCount} (${negPct}%)`}
            />
            <div
              className="bg-blue-600 h-full transition-all duration-300"
              style={{ width: `${posPct}%` }}
              title={`${dataset.positiveLabel}: ${dataset.positiveCount} (${posPct}%)`}
            />
          </div>
          <div className="flex flex-wrap items-center gap-6 mt-2.5 text-xs text-slate-600">
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-xs bg-slate-700 inline-block" aria-hidden="true" />
              <span>
                Majority ({dataset.negativeLabel}):{' '}
                <strong className="font-mono tabular-nums">
                  {dataset.negativeCount.toLocaleString()}
                </strong>
              </span>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-3 h-3 rounded-xs bg-blue-600 inline-block" aria-hidden="true" />
              <span>
                Minority ({dataset.positiveLabel}):{' '}
                <strong className="font-mono tabular-nums">
                  {dataset.positiveCount.toLocaleString()}
                </strong>
              </span>
            </div>
          </div>
        </div>

        {/* Dataset Rationale & Imbalance Handling Explanation */}
        <div className="pt-5 grid md:grid-cols-2 gap-6 text-sm leading-relaxed text-slate-600">
          <div>
            <h3 className="font-display text-xs font-semibold text-slate-900 mb-1.5">
              Dataset Selection & Why Imbalance Matters
            </h3>
            <p>{dataset.rationale}</p>
          </div>
          <div>
            <h3 className="font-display text-xs font-semibold text-slate-900 mb-1.5">
              Active Training Fold Strategy & Domain Stakes
            </h3>
            <p className="mb-2">{strategySummary}</p>
            <p className="text-xs text-slate-500">{dataset.stakeholderContext}</p>
          </div>
        </div>
      </div>
    </section>
  );
}
