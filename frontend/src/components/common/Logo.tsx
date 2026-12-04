import React from 'react';

interface LogoProps {
  size?: number;
  className?: string;
}

export const DriveGuardLogo: React.FC<LogoProps> = ({ size = 36, className = '' }) => {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      <defs>
        <linearGradient id="dgShieldStroke" x1="6" y1="4" x2="34" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#2dd4bf" />
          <stop offset="55%" stopColor="#06b6d4" />
          <stop offset="100%" stopColor="#10b981" />
        </linearGradient>
        <linearGradient id="dgShieldFill" x1="20" y1="4" x2="20" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#14b8a6" stopOpacity="0.24" />
          <stop offset="100%" stopColor="#0f172a" stopOpacity="0.9" />
        </linearGradient>
      </defs>

      {/* Automotive Shield Silhouette */}
      <path
        d="M20 3.5L32.5 8.5V18.8C32.5 26.6 27.1 33.1 20 36.2C12.9 33.1 7.5 26.6 7.5 18.8V8.5L20 3.5Z"
        fill="url(#dgShieldFill)"
        stroke="url(#dgShieldStroke)"
        strokeWidth="1.75"
        strokeLinejoin="round"
      />

      {/* Stylized Vigilance Eye Arc */}
      <path
        d="M12.2 19.5C14.3 15.8 17 14.3 20 14.3C23 14.3 25.7 15.8 27.8 19.5C25.7 23.2 23 24.7 20 24.7C17 24.7 14.3 23.2 12.2 19.5Z"
        stroke="#e2e8f0"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* Iris & Active Telemetry Core */}
      <circle cx="20" cy="19.5" r="2.8" fill="#2dd4bf" />
      <circle cx="21" cy="18.6" r="0.9" fill="#ecfeff" />
    </svg>
  );
};
