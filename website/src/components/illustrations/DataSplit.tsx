// Define the number of samples in the dataset
const sampleCount = 20

// Define which samples belong to the testing set
const testIndices = [2, 7, 13, 16]

// Calculate the number of training samples
const trainingCount = sampleCount - testIndices.length

export default function DataSplit() {
  return (
    <svg
      viewBox="0 0 320 160"
      role="img"
      aria-label="A dataset of 20 samples divided into 16 training samples and 4 testing samples"
    >
      {/* Original dataset label */}
      <text
        x="54"
        y="38"
        textAnchor="middle"
        fontFamily="var(--font-body)"
        fontSize="14"
        fontWeight="600"
        fill="var(--color-text-secondary)"
      >
        Dataset
      </text>

      {/* Original dataset containing 20 samples */}
      {Array.from({ length: sampleCount }, (_, index) => {
        const x = 18 + (index % 5) * 18
        const y = 58 + Math.floor(index / 5) * 18

        const isTestSample = testIndices.includes(index)

        return isTestSample ? (
          <rect
            key={index}
            x={x - 5}
            y={y - 5}
            width="10"
            height="10"
            rx="2"
            transform={`rotate(45 ${x} ${y})`}
            fill="var(--color-link)"
          />
        ) : (
          <circle key={index} cx={x} cy={y} r="5.5" fill="var(--color-focus)" />
        )
      })}

      {/* Branching arrows connecting the dataset to each subset */}
      <g
        fill="none"
        stroke="var(--color-text-muted)"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      >
        {/* Training branch */}
        <path d="M108 85 H120 Q130 85 130 75 V56 Q130 46 140 46 H158" />
        <path d="M152 40 L158 46 L152 52" />

        {/* Testing branch */}
        <path d="M108 85 H120 Q130 85 130 95 V114 Q130 124 140 124 H158" />
        <path d="M152 118 L158 124 L152 130" />
      </g>

      {/* Training set label */}
      <text
        x="239"
        y="18"
        textAnchor="middle"
        fontFamily="var(--font-body)"
        fontSize="14"
        fontWeight="600"
        fill="var(--color-focus)"
      >
        Train · 80%
      </text>

      {/* Generate the 16 training samples */}
      {Array.from({ length: trainingCount }, (_, index) => (
        <circle
          key={index}
          cx={176 + (index % 8) * 18}
          cy={37 + Math.floor(index / 8) * 18}
          r="5.5"
          fill="var(--color-focus)"
        />
      ))}

      {/* Testing set label */}
      <text
        x="239"
        y="103"
        textAnchor="middle"
        fontFamily="var(--font-body)"
        fontSize="14"
        fontWeight="600"
        fill="var(--color-link)"
      >
        Test · 20%
      </text>

      {/* Generate the four testing samples */}
      {testIndices.map((index, position) => {
        const x = 212 + position * 18
        const y = 124

        return (
          <rect
            key={index}
            x={x - 5}
            y={y - 5}
            width="10"
            height="10"
            rx="2"
            transform={`rotate(45 ${x} ${y})`}
            fill="var(--color-link)"
          />
        )
      })}
    </svg>
  )
}
