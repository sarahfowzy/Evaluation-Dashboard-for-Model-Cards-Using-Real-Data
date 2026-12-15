import { Download, Menu } from 'lucide-react';

interface TopBarProps {
  onExportCsv: () => void;
  onToggleMobileMenu: () => void;
}

export function TopBar({ onExportCsv, onToggleMobileMenu }: TopBarProps) {
  return (
    <header className="sticky top-0 z-30 h-14 bg-white/95 backdrop-blur-sm border-b border-slate-200 px-4 lg:px-6 flex items-center justify-between gap-8">
      {/* Zone 1: Single-element brand wordmark */}
      <div className="flex items-center gap-3 shrink-0">
        <button
          type="button"
          onClick={onToggleMobileMenu}
          aria-label="Open experiment controls"
          className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900 rounded-md hover:bg-slate-100 transition-colors"
        >
          <Menu className="w-5 h-5" />
        </button>
        <a
          href="#overview"
          className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
        >
          ModelEval
        </a>
      </div>

      {/* Zone 2: Concise single-line navigation links */}
      <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
        <a
          href="#overview"
          className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
        >
          Dataset
        </a>
        <a
          href="#model-cards"
          className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
        >
          Model Cards
        </a>
        <a
          href="#curves"
          className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
        >
          ROC & PR
        </a>
        <a
          href="#confusion-matrix"
          className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
        >
          Confusion Matrix
        </a>
        <a
          href="#comparison"
          className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
        >
          Analysis
        </a>
      </nav>

      {/* Zone 3: Single primary action */}
      <div className="shrink-0">
        <button
          type="button"
          onClick={onExportCsv}
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-slate-900"
        >
          <Download className="w-3.5 h-3.5" />
          <span>Export Report</span>
        </button>
      </div>
    </header>
  );
}
