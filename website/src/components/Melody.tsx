// Import CSS property types
import type { CSSProperties } from 'react'

// Import Melody animation styles
import './Melody.css'

// Define the properties supported by the Melody component
interface MelodyProps {
  width?: number
  className?: string
}

// Define the nine spectrum bars
const bars = [
  { x: 2, y: 130, width: 32, height: 123, color: 'coral' },
  { x: 39, y: 78, width: 32, height: 156, color: 'orange' },
  { x: 76, y: 38, width: 36, height: 168, color: 'yellow' },
  { x: 119, y: 110, width: 36, height: 121, color: 'pink' },
  { x: 162, y: 151, width: 36, height: 104, color: 'purple' },
  { x: 205, y: 110, width: 36, height: 121, color: 'pink' },
  { x: 248, y: 38, width: 36, height: 168, color: 'yellow' },
  { x: 289, y: 78, width: 32, height: 156, color: 'orange' },
  { x: 326, y: 130, width: 32, height: 123, color: 'teal' },
]

// Define the four circular points
const points = [
  { cx: 94, cy: 16, color: 'yellow' },
  { cx: 137, cy: 88.5, color: 'pink' },
  { cx: 223, cy: 88.5, color: 'pink' },
  { cx: 266, cy: 16, color: 'yellow' },
]

export default function Melody({ width = 128, className = '' }: MelodyProps) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 360 256"
      width={width}
      className={`melody ${className}`.trim()}
      aria-hidden="true"
      focusable="false"
    >
      {/* Generate the individual spectrum bars */}
      {bars.map((bar, index) => (
        <g
          key={bar.x}
          className="melody-bar-group"
          style={{ '--melody-index': index } as CSSProperties}
        >
          <rect
            className="melody-bar"
            x={bar.x}
            y={bar.y}
            width={bar.width}
            height={bar.height}
            rx={bar.width / 2}
            fill={`var(--color-${bar.color})`}
          />
        </g>
      ))}

      {/* Generate the individual circular points */}
      {points.map((point, index) => (
        <circle
          key={point.cx}
          className="melody-point"
          cx={point.cx}
          cy={point.cy}
          r={14.5}
          fill={`var(--color-${point.color})`}
          style={{ '--melody-index': index } as CSSProperties}
        />
      ))}
    </svg>
  )
}
