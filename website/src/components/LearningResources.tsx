// Import reusable interface components
import Container from './Container'
import Card from './Card'
import AppLink from './AppLink'

// Import learning resources styles
import './LearningResources.css'

// Define the available learning resources
const resources = [
  {
    title: 'Learn',
    description:
      'Explore machine learning concepts and understand the mathematics behind them.',
    label: 'Start learning',
    path: '/learn',
  },
  {
    title: 'Playground',
    description:
      'Experiment with datasets, adjust model parameters, and see how predictions change.',
    label: 'Open playground',
    path: '/playground',
  },
  {
    title: 'API Reference',
    description:
      'Explore Mylo’s classes, methods, parameters, and Python examples.',
    label: 'Browse the API',
    path: '/api',
  },
]

export default function LearningResources() {
  return (
    <section className="learning-resources" aria-labelledby="resources-heading">
      <Container size="xl">
        {/* Introduce the available learning resources */}
        <h2 id="resources-heading">Where to go next</h2>

        {/* Generate a card for each learning resource */}
        <div className="resources-grid">
          {resources.map(({ title, description, label, path }) => (
            <Card key={path} className="resource-card">
              <h3>{title}</h3>

              <p>{description}</p>

              <AppLink to={path} variant="text">
                {label}
                <span aria-hidden="true"> →</span>
              </AppLink>
            </Card>
          ))}
        </div>
      </Container>
    </section>
  )
}
