/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      colors: {
        graphite: {
          950: '#101317',
          900: '#14171A',
          800: '#1B1F24',
          700: '#22272E',
          600: '#2E3540',
          500: '#3D4552',
        },
        steel: {
          400: '#7FA6CC',
          500: '#5B8DBE',
          600: '#4574A3',
        },
        amber: {
          400: '#F5BC5C',
          500: '#F2A93B',
          600: '#D48F22',
        },
        signal: {
          ok: '#4CAF7D',
          low: '#5B8DBE',
          medium: '#F2A93B',
          high: '#E5484D',
        },
      },
      fontFamily: {
        display: ['"Space Grotesk"', 'sans-serif'],
        body: ['"Inter"', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'monospace'],
      },
      backgroundImage: {
        'grid-pattern':
          'linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px)',
      },
      backgroundSize: {
        grid: '24px 24px',
      },
      keyframes: {
        scan: {
          '0%': { transform: 'translateY(-100%)' },
          '100%': { transform: 'translateY(100%)' },
        },
        blink: {
          '0%, 100%': { opacity: 1 },
          '50%': { opacity: 0.35 },
        },
      },
      animation: {
        scan: 'scan 1.6s linear infinite',
        blink: 'blink 1.4s ease-in-out infinite',
      },
    },
  },
  plugins: [],
}
