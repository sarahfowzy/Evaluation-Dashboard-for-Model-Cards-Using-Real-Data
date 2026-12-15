import { RefreshCw, X } from 'lucide-react';
import { DATASET_ORDER, DATASETS, DatasetId } from '../data/catalog';
import { ImbalanceStrategy } from '../ml/imbalance';

interface ControlSidebarProps {
  datasetId: DatasetId;
  onChangeDataset: (id: DatasetId) => void;
  strategy: ImbalanceStrategy;
  onChangeStrategy: (s: ImbalanceStrategy) => void;
  threshold: number;
  onChangeThreshold: (t: number) => void;
  onApplyBestF1Threshold: () => void;
  onApplyMinCostThreshold: () => void;
  testRatio: number;
  onChangeTestRatio: (r: number) => void;
  onResampleSeed: () => void;
  costFP: number;
  costFN: number;
  onChangeCostFP: (v: number) => void;
  onChangeCostFN: (v: number) => void;
  isTraining: boolean;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

const STRATEGIES: Array<{ id: ImbalanceStrategy; label: string; detail: string }> = [
  {
    id: 'class_weight',
    label: 'Balanced Weights',
    detail: 'Inverse class-frequency loss weights',
  },
  {
    id: 'smote',
    label: 'SMOTE Oversampling',
    detail: 'Synthetic minority k-NN on train fold',
  },
  {
    id: 'none',
    label: 'None (Baseline)',
    detail: 'Unweighted training distribution',
  },
];

const SPLIT_OPTIONS = [
  { value: 0.2, label: '80 / 20' },
  { value: 0.25, label: '75 / 25' },
  { value: 0.3, label: '70 / 30' },
];

export function ControlSidebar({
  datasetId,
  onChangeDataset,
  strategy,
  onChangeStrategy,
  threshold,
  onChangeThreshold,
  onApplyBestF1Threshold,
  onApplyMinCostThreshold,
  testRatio,
  onChangeTestRatio,
  onResampleSeed,
  costFP,
  costFN,
  onChangeCostFP,
  onChangeCostFN,
  isTraining,
  mobileOpen,
  onCloseMobile,
}: ControlSidebarProps) {
  const dataset = DATASETS[datasetId];

  const content = (
    <div className="flex flex-col gap-6 p-5 text-sm">
      <div className="flex items-center justify-between lg:hidden pb-2 border-b border-slate-200">
        <span className="font-display font-semibold text-slate-900">Experiment Controls</span>
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close controls"
          className="p-1.5 text-slate-500 hover:text-slate-900 rounded-md"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* 1. Real Dataset Selection */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <h2 className="font-display text-xs font-semibold text-slate-500 tracking-wide">
            Real-World Dataset
          </h2>
        </div>
        <div className="flex flex-col gap-1.5">
          {DATASET_ORDER.map((id) => {
            const ds = DATASETS[id];
            const active = id === datasetId;
            return (
              <button
                key={id}
                type="button"
                onClick={() => {
                  onChangeDataset(id);
                  onCloseMobile();
                }}
                className={`text-left px-3 py-2.5 rounded-lg border transition-colors cursor-pointer ${
                  active
                    ? 'bg-slate-900 text-white border-slate-900'
                    : 'bg-white text-slate-700 border-slate-200 hover:border-slate-300 hover:bg-slate-50'
                }`}
              >
                <div className="font-medium text-xs whitespace-nowrap truncate">{ds.shortName}</div>
                <div
                  className={`text-[11px] mt-0.5 font-mono tabular-nums whitespace-nowrap truncate ${
                    active ? 'text-slate-300' : 'text-slate-500'
                  }`}
                >
                  {(ds.positiveRate * 100).toFixed(1)}% pos · {ds.totalRows.toLocaleString()} rows
                </div>
              </button>
            );
          })}
        </div>
      </div>

      <hr className="border-slate-200" />

      {/* 2. Class Imbalance Handling */}
      <div>
        <h2 className="font-display text-xs font-semibold text-slate-500 tracking-wide mb-2">
          Imbalance Mitigation
        </h2>
        <div className="flex flex-col gap-1.5">
          {STRATEGIES.map((s) => {
            const active = strategy === s.id;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => onChangeStrategy(s.id)}
                className={`text-left px-3 py-2 rounded-lg border transition-colors cursor-pointer ${
                  active
                    ? 'bg-blue-50 text-blue-950 border-blue-600'
                    : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                }`}
              >
                <div className="font-medium text-xs">{s.label}</div>
                <div className={`text-[11px] mt-0.5 ${active ? 'text-blue-700' : 'text-slate-500'}`}>
                  {s.detail}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      <hr className="border-slate-200" />

      {/* 3. Decision Threshold Tuning */}
      <div>
        <div className="flex items-center justify-between mb-1.5">
          <label
            htmlFor="threshold-slider"
            className="font-display text-xs font-semibold text-slate-500 tracking-wide"
          >
            Decision Threshold
          </label>
          <span className="font-mono text-xs font-semibold text-slate-900 tabular-nums">
            τ = {threshold.toFixed(2)}
          </span>
        </div>
        <input
          id="threshold-slider"
          type="range"
          min={0.05}
          max={0.95}
          step={0.01}
          value={threshold}
          onChange={(e) => onChangeThreshold(parseFloat(e.target.value))}
          className="w-full accent-blue-600 cursor-pointer"
        />
        <div className="flex justify-between text-[11px] font-mono text-slate-400 tabular-nums mt-0.5">
          <span>0.05 (High Recall)</span>
          <span>0.95 (High Prec.)</span>
        </div>
        <div className="grid grid-cols-3 gap-1.5 mt-2.5">
          <button
            type="button"
            onClick={() => onChangeThreshold(0.5)}
            className="px-2 py-1.5 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-md transition-colors whitespace-nowrap cursor-pointer"
          >
            Default 0.50
          </button>
          <button
            type="button"
            onClick={onApplyBestF1Threshold}
            className="px-2 py-1.5 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-md transition-colors whitespace-nowrap cursor-pointer"
          >
            Max F1
          </button>
          <button
            type="button"
            onClick={onApplyMinCostThreshold}
            className="px-2 py-1.5 text-[11px] font-medium bg-slate-100 hover:bg-slate-200 text-slate-700 rounded-md transition-colors whitespace-nowrap cursor-pointer"
          >
            Min Cost
          </button>
        </div>
      </div>

      <hr className="border-slate-200" />

      {/* 4. Stakeholder Cost Matrix */}
      <div>
        <h2 className="font-display text-xs font-semibold text-slate-500 tracking-wide mb-2">
          Stakeholder Cost Matrix
        </h2>
        <div className="grid grid-cols-2 gap-2.5">
          <div>
            <label
              htmlFor="cost-fn"
              className="block text-[11px] font-medium text-slate-600 mb-1"
              title={dataset.fnDescription}
            >
              False Neg. ({dataset.costUnitLabel})
            </label>
            <input
              id="cost-fn"
              type="number"
              min={1}
              max={100000}
              value={costFN}
              onChange={(e) => onChangeCostFN(Math.max(1, Number(e.target.value) || 1))}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
            />
          </div>
          <div>
            <label
              htmlFor="cost-fp"
              className="block text-[11px] font-medium text-slate-600 mb-1"
              title={dataset.fpDescription}
            >
              False Pos. ({dataset.costUnitLabel})
            </label>
            <input
              id="cost-fp"
              type="number"
              min={1}
              max={100000}
              value={costFP}
              onChange={(e) => onChangeCostFP(Math.max(1, Number(e.target.value) || 1))}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-200 rounded-md text-slate-900 focus:outline-none focus:border-blue-600"
            />
          </div>
        </div>
        <p className="text-[11px] text-slate-500 mt-1.5 leading-relaxed">
          Ratio {(costFN / Math.max(1, costFP)).toFixed(1)}:1 FN-to-FP penalty.
        </p>
      </div>

      <hr className="border-slate-200" />

      {/* 5. Stratified Split & Retrain */}
      <div>
        <div className="flex items-center justify-between mb-2">
          <h2 className="font-display text-xs font-semibold text-slate-500 tracking-wide">
            Stratified Train / Test
          </h2>
        </div>
        <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-lg mb-2.5">
          {SPLIT_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              onClick={() => onChangeTestRatio(opt.value)}
              className={`py-1.5 text-[11px] font-mono font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap ${
                testRatio === opt.value
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={onResampleSeed}
          disabled={isTraining}
          className="w-full inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-lg transition-colors cursor-pointer disabled:opacity-50"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${isTraining ? 'animate-spin' : ''}`} />
          <span>{isTraining ? 'Training Classifiers...' : 'Resample Split & Retrain'}</span>
        </button>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop persistent sidebar */}
      <aside className="hidden lg:block w-[272px] shrink-0 border-r border-slate-200 bg-white min-h-[calc(100vh-3.5rem)]">
        <div className="sticky top-14 max-h-[calc(100vh-3.5rem)] overflow-y-auto">{content}</div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/35"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative w-72 max-w-[85vw] bg-white h-full overflow-y-auto border-r border-slate-200 z-50">
            {content}
          </aside>
        </div>
      )}
    </>
  );
}
