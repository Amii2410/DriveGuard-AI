import React from 'react';
import { RiskLevel } from '../../types';

interface RiskStatusVisualizerProps {
  riskLevel: RiskLevel | 'UNAVAILABLE' | null;
}

export const RiskStatusVisualizer: React.FC<RiskStatusVisualizerProps> = ({ riskLevel }) => {
  // Strictly visual state mapping (no fabricated numerical confidence or percentages)
  const config = (() => {
    switch (riskLevel) {
      case 'NORMAL':
        return {
          stroke: '#10b981',
          trackGlow: 'rgba(16, 185, 129, 0.28)',
          fillFraction: 0.28,
          stateText: 'ATTENTIVE',
          subText: 'Baseline safe state',
          dashed: false,
        };
      case 'WARNING':
        return {
          stroke: '#f59e0b',
          trackGlow: 'rgba(245, 158, 11, 0.35)',
          fillFraction: 0.66,
          stateText: 'WARNING',
          subText: 'Elevated risk cue',
          dashed: false,
        };
      case 'HIGH_RISK':
        return {
          stroke: '#f43f5e',
          trackGlow: 'rgba(244, 63, 94, 0.45)',
          fillFraction: 1.0,
          stateText: 'HIGH RISK',
          subText: 'Immediate attention',
          dashed: false,
        };
      case 'UNAVAILABLE':
        return {
          stroke: '#f59e0b',
          trackGlow: 'rgba(245, 158, 11, 0.16)',
          fillFraction: 0.5,
          stateText: 'NO SIGNAL',
          subText: 'Awaiting telemetry',
          dashed: true,
        };
      default:
        return {
          stroke: '#475569',
          trackGlow: 'transparent',
          fillFraction: 0,
          stateText: 'STANDBY',
          subText: 'Monitoring idle',
          dashed: false,
        };
    }
  })();

  // Semicircular arc geometry (radius = 44, circumference half = pi * 44 ≈ 138.23)
  const r = 44;
  const halfCirc = Math.PI * r;
  const dashOffset = halfCirc * (1 - config.fillFraction);

  return (
    <div className="flex flex-col items-center justify-center select-none">
      <svg width="124" height="72" viewBox="0 0 124 72" className="overflow-visible">
        {/* Background Arc */}
        <path
          d="M 18 60 A 44 44 0 0 1 106 60"
          fill="none"
          stroke="rgba(148, 163, 184, 0.14)"
          strokeWidth="8"
          strokeLinecap="round"
        />

        {/* Active Risk Arc */}
        <path
          d="M 18 60 A 44 44 0 0 1 106 60"
          fill="none"
          stroke={config.stroke}
          strokeWidth="8"
          strokeLinecap="round"
          strokeDasharray={config.dashed ? '6 6' : `${halfCirc}`}
          strokeDashoffset={config.dashed ? 0 : dashOffset}
          style={{
            transition: 'stroke-dashoffset 260ms cubic-bezier(0.16, 1, 0.3, 1), stroke 220ms ease',
            filter: `drop-shadow(0 0 8px ${config.trackGlow})`,
          }}
        />

        {/* Center State Label */}
        <text
          x="62"
          y="50"
          textAnchor="middle"
          fill="#f8fafc"
          fontSize="11"
          fontWeight="700"
          letterSpacing="0.06em"
        >
          {config.stateText}
        </text>
        <text
          x="62"
          y="64"
          textAnchor="middle"
          fill="#94a3b8"
          fontSize="9.5"
        >
          {config.subText}
        </text>
      </svg>
    </div>
  );
};
