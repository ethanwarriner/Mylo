// Getting Started page

// Import reusable code block component
import CodeBlock from '../components/CodeBlock'

// Import reusable content container
import Container from '../components/Container'

// Import page-specific styles
import './GettingStartedPage.css'

// Import reusable navigation links
import AppLink from '../components/AppLink'

// Commands for verifying Python and pip availability
const requirementsCode = `python --version
python -m pip --version`

// Standard installation command
const installationCode = 'python -m pip install mylo-ml'

// Verify that Mylo is installed and accessible
const verificationCode = `python -c "import mylo; from importlib.metadata import version; print(version('mylo-ml'))"`

// Installation command with optional pandas support
const pandasInstallationCode = 'python -m pip install "mylo-ml[pandas]"'

// Example Python implementation of linear regression
const exampleCode = `from mylo.regression import LinearRegression

# Training data
X = [[1], [2], [3], [4]]
y = [3, 5, 7, 9]

# Create and train the model
model = LinearRegression()
model.train(X, y, solver="least_squares")

# Predict an unseen value
prediction = model.predict([[5]])

print(f"Prediction: {prediction[0]:.1f}")
# Output: Prediction: 11.0`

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

        {/* Installation requirements */}
        <section>
          <h2>Requirements</h2>

          <p>
            Mylo requires Python 3.11 or later and uses pip for package
            installation.
          </p>

          <p>
            Before installing Mylo, open your terminal and check that Python and
            pip are available.
          </p>

          <CodeBlock language="bash" code={requirementsCode} />

          <p>
            On macOS and Linux, you may need to use <code>python3</code> instead
            of <code>python</code>. On Windows, you can also use the{' '}
            <code>py</code> launcher.
          </p>

          <p>
            NumPy is installed automatically as a dependency. Support for pandas
            is optional.
          </p>
        </section>

        {/* Installation instructions */}
        <section>
          <h2>Installation</h2>

          <p>
            Mylo is available through the Python Package Index (PyPI). Choose
            the installation option that best suits your project.
          </p>

          {/* Standard installation */}
          <h3>Standard installation</h3>

          <p>
            Install Mylo and its required dependencies using pip. This is
            sufficient for working with Python lists and NumPy arrays.
          </p>

          <CodeBlock language="bash" code={installationCode} />

          {/* Optional pandas installation */}
          <h3>Installation with pandas</h3>

          <p>
            If you plan to work with pandas DataFrames or Series, install Mylo
            with the optional pandas dependency.
          </p>

          <CodeBlock language="bash" code={pandasInstallationCode} />

          <p>
            You only need to run one installation command. If you have already
            installed Mylo, you can add pandas support at any time using the
            second command.
          </p>
        </section>

        {/* Installation verification */}
        <section>
          <h2>Verify your installation</h2>

          <p>
            Run the following command in your terminal to confirm that Python
            can import Mylo and display the installed version.
          </p>

          <CodeBlock language="bash" code={verificationCode} />

          <p>
            If the installation was successful, you should see your installed
            version number, such as <code>0.1.0</code>.
          </p>

          <p>
            If you encounter a <code>ModuleNotFoundError</code>, make sure you
            are using the same Python environment in which you installed Mylo.
          </p>
        </section>

        {/* First machine learning example */}
        <section>
          <h2>Your first model</h2>

          <p>
            Mylo is installed as <code>mylo-ml</code> and imported in Python as{' '}
            <code>mylo</code>.
          </p>

          <p>
            Let's start with linear regression, a machine learning algorithm
            that learns a linear relationship between input features and a
            numerical target.
          </p>

          <h3>Train a linear regression model</h3>

          <p>
            Create a Python file named <code>first_model.py</code> and add the
            following code.
          </p>

          <CodeBlock
            language="python"
            filename="first_model.py"
            code={exampleCode}
          />

          <h3>Run your model</h3>

          <p>
            Open a terminal in the directory containing your Python file and run
            the following command.
          </p>

          <CodeBlock language="bash" code="python first_model.py" />

          <h3>Expected output</h3>

          <CodeBlock language="text" code="Prediction: 11.0" />

          <p>
            The model learned that each increase of one in the input corresponds
            to an increase of two in the output. It then used this relationship
            to predict a value of 11 for an input of 5.
          </p>
        </section>

        {/* Understanding the model's prediction */}
        <section>
          <h2>Understand your prediction</h2>

          <p>
            How did the model arrive at a prediction of 11? Mylo allows you to
            follow the mathematical calculations behind each prediction using{' '}
            <code>model.explain()</code>.
          </p>

          <p>
            Add the following line to the end of <code>first_model.py</code> and
            run the file again.
          </p>

          <CodeBlock language="python" code="model.explain([[5]])" />

          <p>
            Mylo displays the regression equation, substitutes the input values,
            and calculates each feature's contribution to the final prediction.
          </p>

          <p>
            In this example, the model learned a weight of <code>2</code> and a
            bias of <code>1</code>. For an input of <code>5</code>, the
            calculation becomes <code>2 × 5 + 1 = 11</code>.
          </p>

          <p>
            Try changing the input to <code>6</code>. Can you predict the result
            before running the code?
          </p>
        </section>
        {/* Additional documentation */}
        <section>
          <h2>Explore the API</h2>

          <p>
            You've trained your first model, made a prediction, and explored the
            mathematics behind it.
          </p>

          <p>
            Visit the API Reference to explore Mylo's available models, training
            parameters, evaluation metrics, and educational inspection tools.
          </p>

          <AppLink to="/api" variant="text">
            Browse the API Reference
            <span aria-hidden="true"> →</span>
          </AppLink>
        </section>
      </Container>
    </main>
  )
}
