import { ArrowDownRight } from 'lucide-react';
import { DatasetDescriptor } from '../data/catalog';
import { ModelId } from '../ml/classifiers';
import { computeThresholdMetrics } from '../ml/metrics';
import { ExperimentRunResult } from '../ml/pipeline';

interface ModelCardsSectionProps {
  dataset: DatasetDescriptor;
  experiment: ExperimentRunResult;
  threshold: number;
  costFP: number;
  costFN: number;
  selectedModelId: ModelId;
  onSelectModelForMatrix: (id: ModelId) => void;
}

export function ModelCardsSection({
  dataset,
  experiment,
  threshold,
  costFP,
  costFN,
  selectedModelId,
  onSelectModelForMatrix,
}: ModelCardsSectionProps) {
  const bestRocAuc = Math.max(...experiment.models.map((m) => m.curves.rocAuc));
  const computedMetrics = experiment.models.map((m) => ({
    model: m,
    tm: computeThresholdMetrics(
      experiment.split.yTest,
      m.classifier.testProbabilities,
      threshold,
      costFP,
      costFN
    ),
  }));
  const bestF1 = Math.max(...computedMetrics.map((item) => item.tm.f1));

  return (
    <section id="model-cards" className="scroll-mt-20">
      <div className="flex flex-wrap items-end justify-between gap-4 mb-4">
        <div>
          <h2 className="font-display text-xl font-bold text-slate-900">
            Model Cards & Real-Time Evaluation
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Three classifiers trained on the stratified training fold and evaluated at threshold{' '}
            <span className="font-mono text-slate-700 tabular-nums">τ = {threshold.toFixed(2)}</span>.
          </p>
        </div>
        <div className="text-xs text-slate-500 font-mono tabular-nums">
          Total train & eval runtime: {experiment.totalPipelineMs.toFixed(0)} ms
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
        {computedMetrics.map(({ model, tm }) => {
          const { classifier, curves } = model;
          const isTopRoc = Math.abs(curves.rocAuc - bestRocAuc) < 1e-4;
          const isTopF1 = Math.abs(tm.f1 - bestF1) < 1e-4 && tm.f1 > 0;
          const isFocused = selectedModelId === classifier.modelId;

          const topFeatures = classifier.featureImportances.slice(0, 4);
          const savingsPositive = tm.netSavingsVsNaive >= 0;

          return (
            <article
              key={classifier.modelId}
              className={`bg-white rounded-xl border transition-colors flex flex-col justify-between p-5 ${
                isFocused ? 'border-slate-900' : 'border-slate-200'
              }`}
            >
              <div>
                {/* Header: Color line swatch + Title + unboxed metadata */}
                <div className="flex items-start justify-between gap-3 pb-4 border-b border-slate-100">
                  <div className="min-w-0">
                    <div className="flex items-center gap-2.5">
                      <span
                        className="w-3.5 h-1 rounded-xs shrink-0"
                        style={{ backgroundColor: classifier.color }}
                        aria-hidden="true"
                      />
                      <h3 className="font-display text-base font-bold text-slate-900 truncate">
                        {classifier.name}
                      </h3>
                    </div>
                    <div className="mt-1 text-xs text-slate-500 flex flex-wrap items-center gap-x-2">
                      <span>{classifier.family}</span>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums">
                        {classifier.trainDurationMs.toFixed(0)} ms
                      </span>
                    </div>
                  </div>

                  {(isTopRoc || isTopF1) && (
                    <span className="text-[11px] font-semibold text-blue-700 whitespace-nowrap shrink-0">
                      {isTopRoc && isTopF1 ? 'Top AUC & F1' : isTopRoc ? 'Top ROC-AUC' : 'Top F1'}
                    </span>
                  )}
                </div>

                {/* Model description & hyperparameters */}
                <p className="text-xs text-slate-600 leading-relaxed pt-3 pb-4 border-b border-slate-100">
                  {classifier.description}
                  <span className="block mt-1.5 font-mono text-[11px] text-slate-500">
                    {classifier.hyperparameters}
                  </span>
                </p>

                {/* Primary 4 Metrics Grid */}
                <div className="grid grid-cols-2 gap-x-6 gap-y-3.5 py-4 border-b border-slate-100">
                  <div>
                    <div className="text-xs text-slate-500">Precision</div>
                    <div className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums">
                      {(tm.precision * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">Recall (Sensitivity)</div>
                    <div className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums">
                      {(tm.recall * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">F1-Score</div>
                    <div className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums">
                      {tm.f1.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">ROC-AUC</div>
                    <div className="mt-0.5 font-mono text-xl font-semibold text-slate-900 tabular-nums">
                      {curves.rocAuc.toFixed(3)}
                    </div>
                  </div>
                </div>

                {/* Secondary Diagnostics Row */}
                <div className="grid grid-cols-3 gap-3 py-3.5 border-b border-slate-100 text-xs">
                  <div>
                    <div className="text-slate-500">PR-AUC</div>
                    <div className="font-mono font-semibold text-slate-800 tabular-nums mt-0.5">
                      {curves.prAuc.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Bal. Acc.</div>
                    <div className="font-mono font-semibold text-slate-800 tabular-nums mt-0.5">
                      {(tm.balancedAccuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500">Net Savings</div>
                    <div
                      className={`font-mono font-semibold tabular-nums mt-0.5 ${
                        savingsPositive ? 'text-emerald-700' : 'text-red-700'
                      }`}
                    >
                      {savingsPositive ? '+' : '-'}
                      {dataset.costUnitLabel}
                      {Math.abs(Math.round(tm.netSavingsVsNaive)).toLocaleString()}
                    </div>
                  </div>
                </div>

                {/* Top Feature Drivers */}
                <div className="py-4">
                  <div className="text-xs font-medium text-slate-700 mb-2.5">
                    Top Learned Feature Drivers
                  </div>
                  <div className="flex flex-col gap-2">
                    {topFeatures.map((fi) => (
                      <div key={fi.feature} className="text-xs">
                        <div className="flex items-center justify-between gap-2 mb-1">
                          <span className="text-slate-600 truncate">{fi.feature}</span>
                          <span className="font-mono text-[11px] text-slate-500 tabular-nums shrink-0">
                            {fi.signedEffect !== undefined
                              ? `${fi.signedEffect >= 0 ? '+' : ''}${fi.signedEffect.toFixed(2)}`
                              : `${(fi.importance * 100).toFixed(0)}%`}
                          </span>
                        </div>
                        <div className="h-1.5 w-full bg-slate-100 rounded-xs overflow-hidden">
                          <div
                            className="h-full rounded-xs"
                            style={{
                              width: `${Math.max(4, fi.importance * 100)}%`,
                              backgroundColor: classifier.color,
                              opacity: 0.85,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Card Action */}
              <div className="pt-3 border-t border-slate-100 flex items-center justify-between gap-3">
                <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                  Opt. F1 τ = {curves.bestF1Threshold.toFixed(2)}
                </span>
                <button
                  type="button"
                  onClick={() => {
                    onSelectModelForMatrix(classifier.modelId);
                    document
                      .getElementById('confusion-matrix')
                      ?.scrollIntoView({ behavior: 'smooth' });
                  }}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 hover:text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <span>Inspect Matrix</span>
                  <ArrowDownRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
