import React from 'react';
import { AlertCircle, RefreshCw } from 'lucide-react';

interface ErrorStateProps {
  title?: string;
  message: string;
  onRetry?: () => void;
}

export const ErrorState: React.FC<ErrorStateProps> = ({
  title = 'Service Error',
  message,
  onRetry,
}) => {
  return (
    <div className="rounded-xl border border-rose-500/30 bg-rose-950/20 p-6 backdrop-blur-md flex flex-col items-center justify-center text-center max-w-lg mx-auto">
      <div className="p-3 rounded-full bg-rose-950/50 border border-rose-500/40 text-rose-400 mb-3">
        <AlertCircle className="w-6 h-6" />
      </div>
      <h4 className="text-base font-semibold text-rose-300">{title}</h4>
      <p className="text-sm text-slate-400 mt-1.5 leading-relaxed">{message}</p>
      {onRetry && (
        <button
          onClick={onRetry}
          className="mt-4 inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-slate-900 border border-slate-700 hover:border-slate-500 text-sm font-medium text-slate-200 transition-colors"
        >
          <RefreshCw className="w-4 h-4" />
          Retry Connection
        </button>
      )}
    </div>
  );
};
