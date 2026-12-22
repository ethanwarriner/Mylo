// Import reusable layout components
import Container from './Container'
import Card from './Card'

// Import capabilities section styles
import './Capabilities.css'

// Import mathematical illustrations
import DataSplit from './illustrations/DataSplit'
import Classification from './illustrations/Classification'
import ConfusionMatrix from './illustrations/ConfusionMatrix'

export default function Capabilities() {
  return (
    <section className="capabilities" aria-labelledby="capabilities-heading">
      <Container size="xl" className="capabilities-container">
        {/* Section introduction */}
        <div className="capabilities-intro">
          <h2 id="capabilities-heading">What can you do with Mylo?</h2>

          <p>
            Explore the machine learning process, from preparing your data to
            understanding your predictions.
          </p>
        </div>

        {/* Machine learning capabilities */}
        <div className="capabilities-grid">
          {/* Data preprocessing */}
          <Card className="capability-card">
            <div className="capability-illustration">
              <DataSplit />
            </div>

            <h3>Prepare your data</h3>

            <p>
              Split datasets into training and testing sets and standardize your
              features before training a model.
            </p>
          </Card>

          {/* Model training */}
          <Card className="capability-card">
            <div className="capability-illustration">
              <Classification />
            </div>

            <h3>Train your models</h3>

            <p>
              Explore regression and classification using algorithms such as
              linear regression and k-nearest neighbors.
            </p>
          </Card>

          {/* Model evaluation */}
          <Card className="capability-card">
            <div className="capability-illustration">
              <ConfusionMatrix />
            </div>

            <h3>Evaluate predictions</h3>

            <p>
              Measure model performance using metrics such as mean squared
              error, precision, and recall.
            </p>
          </Card>
        </div>
      </Container>
    </section>
  )
}
