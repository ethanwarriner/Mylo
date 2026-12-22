// Getting Started page

// Import reusable code block component
import CodeBlock from '../components/CodeBlock'

// Import reusable content container
import Container from '../components/Container'

// Import page-specific styles
import './GettingStartedPage.css'

// Installation command
const installationCode = 'python -m pip install mylo-ml'

// Example Python implementation
const exampleCode = `from mylo.classification import KNearestNeighbors

# Training data
X_train = [[1], [2], [3], [8], [9], [10]]
y_train = [0, 0, 0, 1, 1, 1]

# Create and train the model
model = KNearestNeighbors()
model.train(X_train, y_train, k=3)

# Predict unseen samples
predictions = model.predict([[2], [9]])

print(predictions)
# Output: [0 1]`

// Getting Started page
export default function GettingStartedPage() {
  return (
    <main id="main-content" tabIndex={-1}>
      <Container size="lg" className="getting-started">
        {/* Page introduction */}
        <header className="getting-started-intro">
          <h1>Getting Started</h1>
          <p>Install Mylo and build your first machine learning model.</p>
        </header>

        {/* Installation instructions */}
        <section>
          <h2>Installation</h2>
          <p>Install Mylo using pip.</p>

          <CodeBlock language="bash" code={installationCode} />
        </section>

        {/* First machine learning example */}
        <section>
          <h2>Your first model</h2>
          <p>
            Train a K-Nearest Neighbors classifier and use it to predict the
            classes of unseen samples.
          </p>

          <CodeBlock
            language="python"
            filename="first_model.py"
            code={exampleCode}
          />
        </section>
      </Container>
    </main>
  )
}
