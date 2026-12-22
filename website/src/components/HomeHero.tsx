// Import reusable interface components
import Container from './Container'
import AppLink from './AppLink'

// Import hero section styles
import './HomeHero.css'

// Import regression visualization
import RegressionPreview from './RegressionPreview'

export default function HomeHero() {
  return (
    <section className="hero" aria-labelledby="hero-heading">
      <Container size="xl" className="hero-container">
        {/* Left column — introduction and navigation */}
        <div className="hero-content">
          <h1 id="hero-heading" className="hero-heading">
            Machine learning,{' '}
            <span className="hero-highlight">step by step.</span>
          </h1>

          <p className="hero-description">
            Mylo is a Python library for exploring how machine learning works.
            Train a model, follow the math, and see how it makes predictions.
          </p>

          {/* Primary calls to action */}
          <div className="hero-actions">
            <AppLink to="/getting-started" variant="primary">
              Get started
              <span aria-hidden="true">→</span>
            </AppLink>

            <AppLink to="/playground" variant="text">
              <svg
                width="16"
                height="16"
                viewBox="0 0 16 16"
                fill="currentColor"
                aria-hidden="true"
              >
                <path d="M3 2L14 8L3 14Z" />
              </svg>
              Open playground
            </AppLink>
          </div>
        </div>

        {/* Right column — interactive regression visualization */}
        <div className="hero-visual">
          <RegressionPreview />
        </div>
      </Container>
    </section>
  )
}
