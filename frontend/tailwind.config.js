/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      fontFamily: {
        sans: [
          'Inter',
          'Manrope',
          'Segoe UI Variable',
          'Segoe UI',
          '-apple-system',
          'BlinkMacSystemFont',
          'sans-serif',
        ],
      },
      colors: {
        automotive: {
          dark: '#040712',
          card: '#090f20',
          border: '#1e293b',
          glow: '#14b8a6',
          cyan: '#38bdf8',
          violet: '#8b5cf6',
          warning: '#f59e0b',
          danger: '#f43f5e',
          success: '#10b981',
        },
      },
      animation: {
        'pulse-subtle': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'glow-red': 'glowRed 1.8s ease-in-out infinite alternate',
        'glow-amber': 'glowAmber 2s ease-in-out infinite alternate',
        'glow-teal': 'glowTeal 2.4s ease-in-out infinite alternate',
      },
      keyframes: {
        glowRed: {
          '0%': { boxShadow: '0 0 12px rgba(244, 63, 94, 0.22)' },
          '100%': { boxShadow: '0 0 28px rgba(244, 63, 94, 0.5)' },
        },
        glowAmber: {
          '0%': { boxShadow: '0 0 10px rgba(245, 158, 11, 0.18)' },
          '100%': { boxShadow: '0 0 24px rgba(245, 158, 11, 0.42)' },
        },
        glowTeal: {
          '0%': { boxShadow: '0 0 10px rgba(20, 184, 166, 0.15)' },
          '100%': { boxShadow: '0 0 22px rgba(20, 184, 166, 0.35)' },
        },
      },
    },
  },
  plugins: [],
};
