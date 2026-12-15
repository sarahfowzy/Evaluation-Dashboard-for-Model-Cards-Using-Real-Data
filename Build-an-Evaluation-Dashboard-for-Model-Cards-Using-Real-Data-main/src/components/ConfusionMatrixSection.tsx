import { useState } from 'react';
import { DatasetDescriptor } from '../data/catalog';
import { ModelId } from '../ml/classifiers';
import { computeThresholdMetrics } from '../ml/metrics';
import { ExperimentRunResult } from '../ml/pipeline';

interface ConfusionMatrixSectionProps {
  dataset: DatasetDescriptor;
  experiment: ExperimentRunResult;
  threshold: number;
  costFP: number;
  costFN: number;
  selectedModelId: ModelId;
  onSelectModel: (id: ModelId) => void;
}

function heatCellBg(ratio: number, isCorrect: boolean): string {
  const clamped = Math.max(0.06, Math.min(1, ratio));
  if (isCorrect) {
    const alpha = 0.08 + clamped * 0.24;
    return `rgba(37, 99, 235, ${alpha.toFixed(3)})`; // Cobalt intensity for correct predictions
  }
  const alpha = 0.06 + clamped * 0.26;
  return `rgba(220, 38, 38, ${alpha.toFixed(3)})`; // Crimson intensity for misclassifications
}

export function ConfusionMatrixSection({
  dataset,
  experiment,
  threshold,
  costFP,
  costFN,
  selectedModelId,
  onSelectModel,
}: ConfusionMatrixSectionProps) {
  const [viewMode, setViewMode] = useState<'all' | 'single'>('all');

  const modelsToShow =
    viewMode === 'all'
      ? experiment.models
      : experiment.models.filter((m) => m.classifier.modelId === selectedModelId);

  return (
    <section id="confusion-matrix" className="scroll-mt-20">
      <div className="flex flex-wrap items-center justify-between gap-4 mb-4">
        <div>
          <h2 className="font-display text-xl font-bold text-slate-900">
            Confusion Matrix Heatmaps
          </h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Held-out test set ({experiment.split.yTest.length} samples) evaluated at{' '}
            <span className="font-mono text-slate-700 tabular-nums">τ = {threshold.toFixed(2)}</span>.
            Shading intensity reflects row-normalized class rate.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
            <button
              type="button"
              onClick={() => setViewMode('all')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                viewMode === 'all'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Compare All (3-Up)
            </button>
            <button
              type="button"
              onClick={() => setViewMode('single')}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                viewMode === 'single'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Single Model Focus
            </button>
          </div>

          {viewMode === 'single' && (
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
              {experiment.models.map((m) => (
                <button
                  key={m.classifier.modelId}
                  type="button"
                  onClick={() => onSelectModel(m.classifier.modelId)}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                    selectedModelId === m.classifier.modelId
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {m.classifier.shortName}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      <div
        className={`grid gap-5 ${
          viewMode === 'all' ? 'grid-cols-1 xl:grid-cols-3' : 'grid-cols-1 max-w-2xl'
        }`}
      >
        {modelsToShow.map((m) => {
          const tm = computeThresholdMetrics(
            experiment.split.yTest,
            m.classifier.testProbabilities,
            threshold,
            costFP,
            costFN
          );
          const { tn, fp, fn, tp } = tm.confusion;
          const actualNeg = Math.max(1, tn + fp);
          const actualPos = Math.max(1, fn + tp);

          const tnRate = tn / actualNeg;
          const fpRate = fp / actualNeg;
          const fnRate = fn / actualPos;
          const tpRate = tp / actualPos;

          const fpDollar = fp * costFP;
          const fnDollar = fn * costFN;

          return (
            <div
              key={m.classifier.modelId}
              className="bg-white border border-slate-200 rounded-xl p-5"
            >
              <div className="flex items-center justify-between gap-2 pb-3 mb-4 border-b border-slate-100">
                <div className="flex items-center gap-2">
                  <span
                    className="w-3 h-1 rounded-xs inline-block"
                    style={{ backgroundColor: m.classifier.color }}
                  />
                  <h3 className="font-display text-sm font-bold text-slate-900">
                    {m.classifier.name}
                  </h3>
                </div>
                <span className="font-mono text-xs text-slate-500 tabular-nums">
                  F1 {tm.f1.toFixed(3)}
                </span>
              </div>

              {/* 2x2 Matrix Grid */}
              <div className="grid grid-cols-[auto_1fr_1fr] gap-2 items-stretch">
                {/* Top-left corner label */}
                <div className="text-[10px] font-medium text-slate-400 flex items-end justify-end pr-1 pb-1">
                  Actual \ Pred
                </div>
                <div className="text-center text-[11px] font-medium text-slate-600 pb-1 truncate">
                  Pred: Neg
                </div>
                <div className="text-center text-[11px] font-medium text-slate-600 pb-1 truncate">
                  Pred: Pos
                </div>

                {/* Row 1: Actual Negative */}
                <div className="flex items-center justify-end pr-2 text-[11px] font-medium text-slate-600">
                  Actual Neg
                </div>
                <div
                  className="rounded-lg border border-slate-200 p-3.5 flex flex-col justify-between min-h-[96px]"
                  style={{ backgroundColor: heatCellBg(tnRate, true) }}
                >
                  <div className="text-[11px] font-medium text-slate-700">True Negative</div>
                  <div className="font-mono text-2xl font-bold text-slate-900 tabular-nums my-0.5">
                    {tn.toLocaleString()}
                  </div>
                  <div className="text-[11px] font-mono text-slate-600 tabular-nums">
                    {(tnRate * 100).toFixed(1)}% of neg
                  </div>
                </div>
                <div
                  className="rounded-lg border border-slate-200 p-3.5 flex flex-col justify-between min-h-[96px]"
                  style={{ backgroundColor: heatCellBg(fpRate, false) }}
                >
                  <div className="text-[11px] font-medium text-red-900">False Positive</div>
                  <div className="font-mono text-2xl font-bold text-red-950 tabular-nums my-0.5">
                    {fp.toLocaleString()}
                  </div>
                  <div className="text-[11px] font-mono text-red-800 tabular-nums">
                    {(fpRate * 100).toFixed(1)}% alarm
                  </div>
                </div>

                {/* Row 2: Actual Positive */}
                <div className="flex items-center justify-end pr-2 text-[11px] font-medium text-slate-600">
                  Actual Pos
                </div>
                <div
                  className="rounded-lg border border-slate-200 p-3.5 flex flex-col justify-between min-h-[96px]"
                  style={{ backgroundColor: heatCellBg(fnRate, false) }}
                >
                  <div className="text-[11px] font-medium text-red-900">False Negative</div>
                  <div className="font-mono text-2xl font-bold text-red-950 tabular-nums my-0.5">
                    {fn.toLocaleString()}
                  </div>
                  <div className="text-[11px] font-mono text-red-800 tabular-nums">
                    {(fnRate * 100).toFixed(1)}% missed
                  </div>
                </div>
                <div
                  className="rounded-lg border border-slate-200 p-3.5 flex flex-col justify-between min-h-[96px]"
                  style={{ backgroundColor: heatCellBg(tpRate, true) }}
                >
                  <div className="text-[11px] font-medium text-slate-700">True Positive</div>
                  <div className="font-mono text-2xl font-bold text-slate-900 tabular-nums my-0.5">
                    {tp.toLocaleString()}
                  </div>
                  <div className="text-[11px] font-mono text-slate-600 tabular-nums">
                    {(tpRate * 100).toFixed(1)}% recall
                  </div>
                </div>
              </div>

              {/* Error Cost Breakdown Footer */}
              <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums">
                <div className="text-slate-600">
                  FP: {dataset.costUnitLabel}
                  {fpDollar.toLocaleString()} · FN: {dataset.costUnitLabel}
                  {fnDollar.toLocaleString()}
                </div>
                <div className="font-semibold text-slate-900">
                  Total Error Cost: {dataset.costUnitLabel}
                  {tm.expectedCost.toLocaleString()}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
