// Define the training samples belonging to Class A
const classA = [
  { x: 42, y: 48 },
  { x: 63, y: 29 },
  { x: 78, y: 65 },
  { x: 101, y: 42 },
  { x: 119, y: 79 },
  { x: 53, y: 91 },
  { x: 86, y: 110 },
  { x: 142, y: 47 },
  { x: 111, y: 119 },
  { x: 158, y: 25 },
  { x: 39, y: 124 },
  { x: 135, y: 98 },
]

// Define the training samples belonging to Class B
const classB = [
  { x: 212, y: 36 },
  { x: 238, y: 55 },
  { x: 269, y: 32 },
  { x: 282, y: 74 },
  { x: 197, y: 77 },
  { x: 226, y: 95 },
  { x: 253, y: 117 },
  { x: 177, y: 110 },
  { x: 207, y: 132 },
  { x: 277, y: 129 },
  { x: 250, y: 82 },
  { x: 161, y: 136 },
]

export default function Classification() {
  return (
    <svg
      viewBox="0 0 320 160"
      role="img"
      aria-label="A binary classification example showing two classes of training samples separated by a diagonal decision boundary"
    >
      {/* Predicted region for Class A */}
      <path
        d="M16 12 H194 L126 148 H16 Z"
        fill="var(--color-math-bias)"
        opacity="0.08"
      />

      {/* Predicted region for Class B */}
      <path
        d="M194 12 H304 V148 H126 Z"
        fill="var(--color-link)"
        opacity="0.08"
      />

      {/* Decision boundary */}
      <line
        x1="194"
        y1="12"
        x2="126"
        y2="148"
        stroke="var(--color-text-secondary)"
        strokeWidth="2"
        strokeDasharray="6 6"
        strokeLinecap="round"
      />

      {/* Class A training samples */}
      {classA.map((point, index) => (
        <circle
          key={index}
          cx={point.x}
          cy={point.y}
          r="5.5"
          fill="var(--color-math-bias)"
        />
      ))}

      {/* Class B training samples */}
      {classB.map((point, index) => (
        <rect
          key={index}
          x={point.x - 5}
          y={point.y - 5}
          width="10"
          height="10"
          rx="2"
          transform={`rotate(45 ${point.x} ${point.y})`}
          fill="var(--color-link)"
        />
      ))}
    </svg>
  )
}
