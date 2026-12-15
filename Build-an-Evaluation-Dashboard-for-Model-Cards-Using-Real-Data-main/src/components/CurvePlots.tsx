import { useState } from 'react';
import { DatasetDescriptor } from '../data/catalog';
import { computeThresholdMetrics } from '../ml/metrics';
import { ExperimentRunResult } from '../ml/pipeline';

interface CurvePlotsProps {
  dataset: DatasetDescriptor;
  experiment: ExperimentRunResult;
  threshold: number;
  costFP: number;
  costFN: number;
}

const CHART_W = 460;
const CHART_H = 340;
const PAD = { top: 20, right: 20, bottom: 44, left: 52 };
const PLOT_W = CHART_W - PAD.left - PAD.right;
const PLOT_H = CHART_H - PAD.top - PAD.bottom;

function toSvgX(v: number): number {
  return PAD.left + Math.max(0, Math.min(1, v)) * PLOT_W;
}

function toSvgY(v: number): number {
  return PAD.top + (1 - Math.max(0, Math.min(1, v))) * PLOT_H;
}

export function CurvePlots({
  dataset,
  experiment,
  threshold,
  costFP,
  costFN,
}: CurvePlotsProps) {
  const [rocHoverX, setRocHoverX] = useState<number | null>(null);
  const [prHoverX, setPrHoverX] = useState<number | null>(null);
  const [sweepModelIdx, setSweepModelIdx] = useState<number>(2); // Default Gradient Boost or highest ROC-AUC

  const activeSweepModel = experiment.models[sweepModelIdx] ?? experiment.models[0];

  // Current operating point for each model at threshold τ
  const operatingPoints = experiment.models.map((m) => {
    const tm = computeThresholdMetrics(
      experiment.split.yTest,
      m.classifier.testProbabilities,
      threshold,
      costFP,
      costFN
    );
    return {
      modelId: m.classifier.modelId,
      shortName: m.classifier.shortName,
      color: m.classifier.color,
      fpr: tm.fpr,
      tpr: tm.recall,
      precision: tm.precision,
      recall: tm.recall,
      f1: tm.f1,
    };
  });

  // Helper to find closest curve point at hovered X
  const getNearestAtX = <T,>(
    pts: T[],
    getX: (p: T) => number,
    targetX: number
  ): T => {
    let best = pts[0];
    let bestDist = Infinity;
    for (const p of pts) {
      const d = Math.abs(getX(p) - targetX);
      if (d < bestDist) {
        bestDist = d;
        best = p;
      }
    }
    return best;
  };

  const ticks = [0, 0.25, 0.5, 0.75, 1.0];

  return (
    <section id="curves" className="scroll-mt-20">
      <div className="mb-4">
        <h2 className="font-display text-xl font-bold text-slate-900">
          Discrimination Curves & Operating Thresholds
        </h2>
        <p className="text-sm text-slate-500 mt-0.5">
          Circular markers denote each classifier&apos;s exact operating point at the active
          threshold{' '}
          <span className="font-mono text-slate-700 tabular-nums">τ = {threshold.toFixed(2)}</span>.
        </p>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        {/* 1. ROC Curve */}
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="font-display text-base font-bold text-slate-900">
                Receiver Operating Characteristic (ROC)
              </h3>
              <p className="text-xs text-slate-500">
                True Positive Rate vs. False Positive Rate across all cutoffs
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums">
              {experiment.models.map((m) => (
                <span key={m.classifier.modelId} className="inline-flex items-center gap-1.5">
                  <span
                    className="w-2.5 h-0.5 inline-block"
                    style={{ backgroundColor: m.classifier.color }}
                  />
                  <span className="text-slate-700">
                    {m.classifier.shortName}: <strong>{m.curves.rocAuc.toFixed(3)}</strong>
                  </span>
                </span>
              ))}
            </div>
          </div>

          <div className="relative">
            <svg
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="ROC curve comparing all three trained classifiers"
              onMouseMove={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const relX = ((e.clientX - rect.left) / rect.width) * CHART_W;
                const norm = (relX - PAD.left) / PLOT_W;
                if (norm >= 0 && norm <= 1) setRocHoverX(norm);
                else setRocHoverX(null);
              }}
              onMouseLeave={() => setRocHoverX(null)}
            >
              {/* Grid lines */}
              {ticks.map((t) => (
                <g key={t}>
                  <line
                    x1={toSvgX(0)}
                    y1={toSvgY(t)}
                    x2={toSvgX(1)}
                    y2={toSvgY(t)}
                    stroke="#E2E8F0"
                    strokeWidth={1}
                  />
                  <line
                    x1={toSvgX(t)}
                    y1={toSvgY(0)}
                    x2={toSvgX(t)}
                    y2={toSvgY(1)}
                    stroke="#E2E8F0"
                    strokeWidth={1}
                  />
                  <text
                    x={PAD.left - 8}
                    y={toSvgY(t) + 3.5}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    {t.toFixed(2)}
                  </text>
                  <text
                    x={toSvgX(t)}
                    y={CHART_H - PAD.bottom + 16}
                    textAnchor="middle"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    {t.toFixed(2)}
                  </text>
                </g>
              ))}

              {/* Diagonal random baseline */}
              <line
                x1={toSvgX(0)}
                y1={toSvgY(0)}
                x2={toSvgX(1)}
                y2={toSvgY(1)}
                stroke="#94A3B8"
                strokeWidth={1.25}
                strokeDasharray="5 4"
              />
              <text
                x={toSvgX(0.68)}
                y={toSvgY(0.62)}
                className="fill-slate-400 text-[10px] font-mono"
                transform={`rotate(-35 ${toSvgX(0.68)} ${toSvgY(0.62)})`}
              >
                Random (0.500)
              </text>

              {/* Model curves */}
              {experiment.models.map((m) => {
                const points = m.curves.rocCurve
                  .map((p) => `${toSvgX(p.fpr).toFixed(1)},${toSvgY(p.tpr).toFixed(1)}`)
                  .join(' ');
                return (
                  <polyline
                    key={m.classifier.modelId}
                    fill="none"
                    stroke={m.classifier.color}
                    strokeWidth={2.25}
                    strokeLinejoin="round"
                    points={points}
                  />
                );
              })}

              {/* Live operating point markers */}
              {operatingPoints.map((op) => (
                <g key={op.modelId}>
                  <circle
                    cx={toSvgX(op.fpr)}
                    cy={toSvgY(op.tpr)}
                    r={5}
                    fill="#FFFFFF"
                    stroke={op.color}
                    strokeWidth={2.5}
                  />
                </g>
              ))}

              {/* Hover crosshair */}
              {rocHoverX !== null && (
                <line
                  x1={toSvgX(rocHoverX)}
                  y1={toSvgY(0)}
                  x2={toSvgX(rocHoverX)}
                  y2={toSvgY(1)}
                  stroke="#334155"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
              )}

              {/* Axis titles */}
              <text
                x={PAD.left + PLOT_W / 2}
                y={CHART_H - 8}
                textAnchor="middle"
                className="fill-slate-600 text-[11px] font-medium"
              >
                False Positive Rate (1 − Specificity)
              </text>
              <text
                x={14}
                y={PAD.top + PLOT_H / 2}
                textAnchor="middle"
                transform={`rotate(-90 14 ${PAD.top + PLOT_H / 2})`}
                className="fill-slate-600 text-[11px] font-medium"
              >
                True Positive Rate (Recall)
              </text>
            </svg>

            {/* Hover or active threshold readout bar */}
            <div className="mt-2 pt-2.5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-600 tabular-nums">
              {rocHoverX !== null ? (
                <>
                  <span className="text-slate-900 font-semibold">
                    At FPR ≈ {rocHoverX.toFixed(2)}:
                  </span>
                  <div className="flex flex-wrap gap-3">
                    {experiment.models.map((m) => {
                      const pt = getNearestAtX(m.curves.rocCurve, (p) => p.fpr, rocHoverX);
                      return (
                        <span key={m.classifier.modelId} style={{ color: m.classifier.color }}>
                          {m.classifier.shortName}: TPR {pt.tpr.toFixed(2)} (τ≈{pt.threshold.toFixed(2)})
                        </span>
                      );
                    })}
                  </div>
                </>
              ) : (
                <>
                  <span>Active operating points (τ={threshold.toFixed(2)}):</span>
                  <div className="flex flex-wrap gap-3">
                    {operatingPoints.map((op) => (
                      <span key={op.modelId} style={{ color: op.color }}>
                        {op.shortName}: ({op.fpr.toFixed(2)}, {op.tpr.toFixed(2)})
                      </span>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        </div>

        {/* 2. Precision-Recall Curve */}
        <div className="bg-white border border-slate-200 rounded-xl p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div>
              <h3 className="font-display text-base font-bold text-slate-900">
                Precision–Recall Curve (PR-AUC)
              </h3>
              <p className="text-xs text-slate-500">
                Critical for imbalanced classes; dashed line marks {(dataset.positiveRate * 100).toFixed(1)}% prevalence baseline
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-3 text-xs font-mono tabular-nums">
              {experiment.models.map((m) => (
                <span key={m.classifier.modelId} className="inline-flex items-center gap-1.5">
                  <span
                    className="w-2.5 h-0.5 inline-block"
                    style={{ backgroundColor: m.classifier.color }}
                  />
                  <span className="text-slate-700">
                    {m.classifier.shortName}: <strong>{m.curves.prAuc.toFixed(3)}</strong>
                  </span>
                </span>
              ))}
            </div>
          </div>

          <div className="relative">
            <svg
              viewBox={`0 0 ${CHART_W} ${CHART_H}`}
              className="w-full h-auto select-none"
              role="img"
              aria-label="Precision-Recall curve comparing all three trained classifiers"
              onMouseMove={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                const relX = ((e.clientX - rect.left) / rect.width) * CHART_W;
                const norm = (relX - PAD.left) / PLOT_W;
                if (norm >= 0 && norm <= 1) setPrHoverX(norm);
                else setPrHoverX(null);
              }}
              onMouseLeave={() => setPrHoverX(null)}
            >
              {ticks.map((t) => (
                <g key={t}>
                  <line
                    x1={toSvgX(0)}
                    y1={toSvgY(t)}
                    x2={toSvgX(1)}
                    y2={toSvgY(t)}
                    stroke="#E2E8F0"
                    strokeWidth={1}
                  />
                  <line
                    x1={toSvgX(t)}
                    y1={toSvgY(0)}
                    x2={toSvgX(t)}
                    y2={toSvgY(1)}
                    stroke="#E2E8F0"
                    strokeWidth={1}
                  />
                  <text
                    x={PAD.left - 8}
                    y={toSvgY(t) + 3.5}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    {t.toFixed(2)}
                  </text>
                  <text
                    x={toSvgX(t)}
                    y={CHART_H - PAD.bottom + 16}
                    textAnchor="middle"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    {t.toFixed(2)}
                  </text>
                </g>
              ))}

              {/* Positive prevalence no-skill baseline */}
              <line
                x1={toSvgX(0)}
                y1={toSvgY(dataset.positiveRate)}
                x2={toSvgX(1)}
                y2={toSvgY(dataset.positiveRate)}
                stroke="#94A3B8"
                strokeWidth={1.25}
                strokeDasharray="5 4"
              />
              <text
                x={toSvgX(0.98)}
                y={toSvgY(dataset.positiveRate) - 6}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono"
              >
                No-skill ({dataset.positiveRate.toFixed(3)})
              </text>

              {experiment.models.map((m) => {
                const points = m.curves.prCurve
                  .map((p) => `${toSvgX(p.recall).toFixed(1)},${toSvgY(p.precision).toFixed(1)}`)
                  .join(' ');
                return (
                  <polyline
                    key={m.classifier.modelId}
                    fill="none"
                    stroke={m.classifier.color}
                    strokeWidth={2.25}
                    strokeLinejoin="round"
                    points={points}
                  />
                );
              })}

              {operatingPoints.map((op) => (
                <circle
                  key={op.modelId}
                  cx={toSvgX(op.recall)}
                  cy={toSvgY(op.precision)}
                  r={5}
                  fill="#FFFFFF"
                  stroke={op.color}
                  strokeWidth={2.5}
                />
              ))}

              {prHoverX !== null && (
                <line
                  x1={toSvgX(prHoverX)}
                  y1={toSvgY(0)}
                  x2={toSvgX(prHoverX)}
                  y2={toSvgY(1)}
                  stroke="#334155"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
              )}

              <text
                x={PAD.left + PLOT_W / 2}
                y={CHART_H - 8}
                textAnchor="middle"
                className="fill-slate-600 text-[11px] font-medium"
              >
                Recall (True Positive Rate)
              </text>
              <text
                x={14}
                y={PAD.top + PLOT_H / 2}
                textAnchor="middle"
                transform={`rotate(-90 14 ${PAD.top + PLOT_H / 2})`}
                className="fill-slate-600 text-[11px] font-medium"
              >
                Precision (Positive Predictive Value)
              </text>
            </svg>

            <div className="mt-2 pt-2.5 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-600 tabular-nums">
              {prHoverX !== null ? (
                <>
                  <span className="text-slate-900 font-semibold">
                    At Recall ≈ {prHoverX.toFixed(2)}:
                  </span>
                  <div className="flex flex-wrap gap-3">
                    {experiment.models.map((m) => {
                      const pt = getNearestAtX(m.curves.prCurve, (p) => p.recall, prHoverX);
                      return (
                        <span key={m.classifier.modelId} style={{ color: m.classifier.color }}>
                          {m.classifier.shortName}: Prec {pt.precision.toFixed(2)}
                        </span>
                      );
                    })}
                  </div>
                </>
              ) : (
                <>
                  <span>Active (Recall, Precision):</span>
                  <div className="flex flex-wrap gap-3">
                    {operatingPoints.map((op) => (
                      <span key={op.modelId} style={{ color: op.color }}>
                        {op.shortName}: ({op.recall.toFixed(2)}, {op.precision.toFixed(2)})
                      </span>
                    ))}
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* 3. Threshold Trade-off Sweep */}
      <div className="mt-5 bg-white border border-slate-200 rounded-xl p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 mb-3">
          <div>
            <h3 className="font-display text-base font-bold text-slate-900">
              Precision / Recall / F1 Threshold Trade-Off Curve
            </h3>
            <p className="text-xs text-slate-500">
              Shows how moving the decision cutoff τ trades False Positives against False Negatives
            </p>
          </div>
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg">
            {experiment.models.map((m, idx) => (
              <button
                key={m.classifier.modelId}
                type="button"
                onClick={() => setSweepModelIdx(idx)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  sweepModelIdx === idx
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {m.classifier.shortName}
              </button>
            ))}
          </div>
        </div>

        <svg
          viewBox="0 0 880 210"
          className="w-full h-auto select-none"
          role="img"
          aria-label="Threshold sweep curve for Precision, Recall, and F1"
        >
          {[0, 0.25, 0.5, 0.75, 1.0].map((v) => {
            const y = 16 + (1 - v) * 150;
            return (
              <g key={v}>
                <line x1={52} y1={y} x2={850} y2={y} stroke="#E2E8F0" strokeWidth={1} />
                <text
                  x={44}
                  y={y + 3.5}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] font-mono"
                >
                  {v.toFixed(2)}
                </text>
              </g>
            );
          })}
          {[0.05, 0.25, 0.5, 0.75, 0.95].map((t) => {
            const x = 52 + ((t - 0.05) / 0.9) * 798;
            return (
              <text
                key={t}
                x={x}
                y={184}
                textAnchor="middle"
                className="fill-slate-500 text-[10px] font-mono"
              >
                τ={t.toFixed(2)}
              </text>
            );
          })}

          {/* Precision, Recall, F1 polylines */}
          {(['precision', 'recall', 'f1'] as const).map((metric) => {
            const color =
              metric === 'precision' ? '#2563EB' : metric === 'recall' ? '#059669' : '#0F172A';
            const pts = activeSweepModel.curves.sweep
              .map((p) => {
                const x = 52 + ((p.threshold - 0.05) / 0.9) * 798;
                const y = 16 + (1 - p[metric]) * 150;
                return `${x.toFixed(1)},${y.toFixed(1)}`;
              })
              .join(' ');
            return (
              <polyline
                key={metric}
                fill="none"
                stroke={color}
                strokeWidth={metric === 'f1' ? 2.5 : 2}
                strokeDasharray={metric === 'f1' ? undefined : undefined}
                points={pts}
              />
            );
          })}

          {/* Vertical active threshold marker */}
          {(() => {
            const x = 52 + ((threshold - 0.05) / 0.9) * 798;
            return (
              <g>
                <line
                  x1={x}
                  y1={16}
                  x2={x}
                  y2={166}
                  stroke="#DC2626"
                  strokeWidth={1.5}
                  strokeDasharray="4 3"
                />
                <text
                  x={Math.min(820, Math.max(82, x))}
                  y={12}
                  textAnchor="middle"
                  className="fill-red-600 text-[10px] font-mono font-semibold"
                >
                  Active τ={threshold.toFixed(2)}
                </text>
              </g>
            );
          })()}
        </svg>

        <div className="flex flex-wrap items-center justify-between gap-4 pt-2 border-t border-slate-100 text-xs text-slate-600">
          <div className="flex items-center gap-5">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-blue-600 inline-block" /> Precision
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-emerald-600 inline-block" /> Recall
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-3 h-0.5 bg-slate-900 inline-block" /> F1-Score
            </span>
          </div>
          <span className="font-mono text-[11px] text-slate-500 tabular-nums">
            Peak F1 for {activeSweepModel.classifier.shortName}:{' '}
            {activeSweepModel.curves.bestF1Score.toFixed(3)} at τ ={' '}
            {activeSweepModel.curves.bestF1Threshold.toFixed(2)}
          </span>
        </div>
      </div>
    </section>
  );
}
