// Import React's unique identifier generator
import { useId } from 'react'

// Import regression visualization styles
import './RegressionPreview.css'

// Define the training data displayed on the graph
const dataPoints = [
  { x: 0.5, y: 3, color: 'coral' },
  { x: 1.5, y: 2.75, color: 'orange' },
  { x: 2.5, y: 5.5, color: 'yellow' },
  { x: 3.5, y: 8.75, color: 'pink' },
  { x: 4.5, y: 10, color: 'teal' },
]

// Define the graph boundaries
const xMax = 5
const yMax = 12

// Define the drawable graph dimensions
const graphWidth = 480
const graphHeight = 240

// Reserve space for axis labels
const offsetX = 40
const offsetY = 20

// Define the linear regression parameters
const weight = 2
const bias = 1

// Convert mathematical x coordinates into SVG coordinates
function scaleX(x: number) {
  return offsetX + (x / xMax) * graphWidth
}

// Convert mathematical y coordinates into SVG coordinates
function scaleY(y: number) {
  return offsetY + graphHeight - (y / yMax) * graphHeight
}

// Calculate the predicted value
function predict(x: number) {
  return weight * x + bias
}

export default function RegressionPreview() {
  // Prevent gradient ID conflicts between multiple graphs
  const gradientId = useId()

  return (
    <div className="regression-preview">
      <svg
        className="regression-graph"
        viewBox="0 0 540 300"
        width="100%"
        role="img"
        aria-label="Linear regression graph showing five training points and the fitted line y equals 2x plus 1"
      >
        {/* Define the spectrum gradient */}
        <defs>
          <linearGradient id={gradientId} x1="0%" x2="100%">
            <stop offset="0%" stopColor="var(--color-coral)" />
            <stop offset="25%" stopColor="var(--color-orange)" />
            <stop offset="45%" stopColor="var(--color-yellow)" />
            <stop offset="65%" stopColor="var(--color-pink)" />
            <stop offset="82%" stopColor="var(--color-purple)" />
            <stop offset="100%" stopColor="var(--color-teal)" />
          </linearGradient>
        </defs>

        {/* Vertical grid lines and x-axis labels */}
        {[0, 1, 2, 3, 4, 5].map((x) => (
          <g key={x}>
            <line
              className="regression-grid"
              x1={scaleX(x)}
              y1={scaleY(0)}
              x2={scaleX(x)}
              y2={scaleY(yMax)}
            />

            <text
              className="regression-axis-label"
              x={scaleX(x)}
              y={scaleY(0) + 28}
              textAnchor="middle"
            >
              {x}
            </text>
          </g>
        ))}

        {/* Horizontal grid lines and y-axis labels */}
        {[0, 3, 6, 9, 12].map((y) => (
          <g key={y}>
            <line
              className="regression-grid"
              x1={scaleX(0)}
              y1={scaleY(y)}
              x2={scaleX(xMax)}
              y2={scaleY(y)}
            />

            <text
              className="regression-axis-label"
              x={offsetX - 14}
              y={scaleY(y)}
              textAnchor="end"
              dominantBaseline="middle"
            >
              {y}
            </text>
          </g>
        ))}

        {/* Linear regression equation */}
        <text className="regression-equation" x={offsetX + 20} y={offsetY + 32}>
          y = {weight}x + {bias}
        </text>

        {/* Regression line */}
        <line
          className="regression-line"
          x1={scaleX(0)}
          y1={scaleY(predict(0))}
          x2={scaleX(xMax)}
          y2={scaleY(predict(xMax))}
          stroke={`url(#${gradientId})`}
          strokeLinecap="round"
        />

        {/* Training data points */}
        {dataPoints.map((point) => (
          <circle
            key={point.x}
            className="regression-point"
            cx={scaleX(point.x)}
            cy={scaleY(point.y)}
            r={10}
            fill={`var(--color-${point.color})`}
          />
        ))}
      </svg>
      {/* Python implementation of the regression model */}
      <pre
        className="regression-code"
        aria-label="Python linear regression example"
      >
        <code>
          {/* Initialize the linear regression model */}
          <span className="syntax-variable">model</span>
          {' = '}
          <span className="syntax-class">LinearRegression</span>
          {'()\n'}

          {/* Train the model using least squares */}
          <span className="syntax-variable">model</span>
          {'.'}
          <span className="syntax-method">train</span>
          {'(X, y, solver='}
          <span className="syntax-string">"least_squares"</span>
          {')\n'}

          {/* Predict the output for an input of five */}
          <span className="syntax-variable">model</span>
          {'.'}
          <span className="syntax-method">predict</span>
          {'([['}
          <span className="syntax-number">5</span>
          {']])  '}
          <span className="syntax-comment"># predicts {predict(5)}</span>
        </code>
      </pre>
    </div>
  )
}
