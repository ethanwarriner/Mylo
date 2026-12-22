// Import reusable interface components
import Container from '../components/Container'
import AppLink from '../components/AppLink'

// Import page-specific styles
import './NotFoundPage.css'

export default function NotFoundPage() {
  return (
    <main id="main-content" tabIndex={-1} className="not-found">
      <Container size="sm" className="not-found-content">
        {/* HTTP error code */}
        <p className="not-found-code">404</p>

        {/* Page heading */}
        <h1>Page not found</h1>

        {/* Explanation */}
        <p className="not-found-description">
          The page you're looking for doesn't exist or may have been moved.
        </p>

        {/* Navigation options */}
        <div className="not-found-actions">
          <AppLink to="/" variant="primary">
            Return home
          </AppLink>

          <AppLink to="/getting-started" variant="secondary">
            Getting Started
          </AppLink>
        </div>
      </Container>
    </main>
  )
}
