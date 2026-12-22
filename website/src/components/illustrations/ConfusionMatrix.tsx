// Define the classification results
// Rows represent actual classes
// Columns represent predicted classes
const matrix = [
  [46, 4],
  [6, 44],
]

// Define the class names
const labels = ['A', 'B']

// Define the dimensions of each matrix cell
const cellWidth = 96
const cellHeight = 52
const gap = 4

// Define the starting position of the matrix
const offsetX = 78
const offsetY = 44

export default function ConfusionMatrix() {
  return (
    <svg
      viewBox="0 0 320 160"
      role="img"
      aria-label="Confusion matrix showing 46 correct Class A predictions, 44 correct Class B predictions and 10 incorrect predictions"
      fontFamily="var(--font-body)"
    >
      {/* Predicted class axis heading */}
      <text
        x="176"
        y="14"
        textAnchor="middle"
        fontSize="14"
        fontWeight="600"
        fill="var(--color-text-secondary)"
      >
        Predicted
      </text>

      {/* Actual class axis heading */}
      <text
        x="30"
        y="98"
        textAnchor="middle"
        fontSize="14"
        fontWeight="600"
        fill="var(--color-text-secondary)"
        transform="rotate(-90 30 98)"
      >
        Actual
      </text>

      {/* Column labels */}
      {labels.map((label, index) => (
        <text
          key={label}
          x={offsetX + index * (cellWidth + gap) + cellWidth / 2}
          y="35"
          textAnchor="middle"
          fontSize="14"
          fontWeight="600"
          fill="var(--color-text-secondary)"
        >
          {label}
        </text>
      ))}

      {/* Row labels */}
      {labels.map((label, index) => (
        <text
          key={label}
          x="60"
          y={offsetY + index * (cellHeight + gap) + cellHeight / 2}
          textAnchor="middle"
          dominantBaseline="middle"
          fontSize="14"
          fontWeight="600"
          fill="var(--color-text-secondary)"
        >
          {label}
        </text>
      ))}

      {/* Generate the confusion matrix cells */}
      {matrix.map((row, rowIndex) =>
        row.map((value, columnIndex) => {
          const x = offsetX + columnIndex * (cellWidth + gap)
          const y = offsetY + rowIndex * (cellHeight + gap)

          // Determine whether the prediction is correct
          const isCorrect = rowIndex === columnIndex

          return (
            <g key={`${rowIndex}-${columnIndex}`}>
              {/* Cell background */}
              <rect
                x={x}
                y={y}
                width={cellWidth}
                height={cellHeight}
                rx="8"
                fill="var(--color-focus)"
                fillOpacity={isCorrect ? 0.35 : 0.08}
                stroke="var(--color-focus)"
                strokeOpacity={isCorrect ? 0.6 : 0.2}
              />

              {/* Prediction count */}
              <text
                x={x + cellWidth / 2}
                y={y + cellHeight / 2}
                textAnchor="middle"
                dominantBaseline="middle"
                fontFamily="var(--font-mono)"
                fontSize="20"
                fontWeight="600"
                fill="var(--color-text-primary)"
              >
                {value}
              </text>
            </g>
          )
        }),
      )}
    </svg>
  )
}
