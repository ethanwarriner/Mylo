// Import React state management
import { useState } from 'react'

// Import reusable layout components
import Container from './Container'

// Import model inspection styles
import './ModelInspection.css'

// Define the parameters of the example regression model
const weight = 2
const bias = 1

export default function ModelInspection() {
  // Track the input selected by the visitor
  const [input, setInput] = useState(5)

  // Calculate the prediction using the regression equation
  const prediction = weight * input + bias

  return (
    <section className="model-inspection" aria-labelledby="inspection-heading">
      <Container size="xl">
        <div className="inspection-layout">
          {/* Introduce Mylo's educational inspection tools */}
          <div className="inspection-content">
            <h2 id="inspection-heading">See how a prediction is made.</h2>

            <p>
              Explore what your model learned and follow the calculations behind
              its predictions.
            </p>

            <ul className="inspection-methods">
              <li>
                <code>model.summary()</code>
                <span>Examine your trained model.</span>
              </li>

              <li>
                <code>model.explain()</code>
                <span>Trace a prediction step by step.</span>
              </li>

              <li>
                <code>model.show_shapes()</code>
                <span>Understand the dimensions of your data.</span>
              </li>
            </ul>
          </div>

          {/* Interactive linear regression demonstration */}
          <div className="inspection-demo">
            <div className="inspection-demo-header">
              <code>model.explain([[{input}]])</code>
            </div>

            {/* Display the regression calculation */}
            <div className="inspection-calculation">
              <div className="inspection-equation">
                <span className="inspection-weight">{weight}</span>
                <span>×</span>
                <span className="inspection-input">{input}</span>
                <span>+</span>
                <span className="inspection-bias">{bias}</span>
                <span>=</span>
                <output
                  className="inspection-prediction"
                  htmlFor="inspection-slider"
                  aria-label="Prediction"
                >
                  {prediction}
                </output>
              </div>

              {/* Explain the colours used in the equation */}
              <ul className="inspection-legend">
                <li className="inspection-weight">Weight</li>
                <li className="inspection-input">Input</li>
                <li className="inspection-bias">Bias</li>
                <li className="inspection-prediction">Prediction</li>
              </ul>
            </div>

            {/* Allow visitors to experiment with different inputs */}
            <div className="inspection-controls">
              <label htmlFor="inspection-slider">Change the input</label>

              <input
                id="inspection-slider"
                type="range"
                min="0"
                max="10"
                step="1"
                value={input}
                onChange={(event) => setInput(Number(event.target.value))}
              />

              <div className="inspection-range" aria-hidden="true">
                <span>0</span>
                <span>10</span>
              </div>
            </div>
          </div>
        </div>
      </Container>
    </section>
  )
}
