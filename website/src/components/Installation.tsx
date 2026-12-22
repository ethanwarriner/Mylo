// Import reusable interface components
import Container from './Container'
import AppLink from './AppLink'
import CopyButton from './CopyButton'

// Import installation styles
import './Installation.css'

// Define the Python installation command
const installationCommand = 'python -m pip install mylo-ml'

export default function Installation() {
  return (
    <section className="installation" aria-labelledby="installation-heading">
      <Container size="xl" className="installation-container">
        {/* Installation introduction */}
        <div className="installation-content">
          <h2 id="installation-heading">Install Mylo</h2>

          <p>
            Install Mylo using pip and start building your first machine
            learning model.
          </p>

          {/* Additional installation resources */}
          <div className="installation-links">
            <AppLink to="/getting-started" variant="text">
              Getting Started
            </AppLink>

            <AppLink href="https://pypi.org/project/mylo-ml/" variant="text">
              PyPI
              <span aria-hidden="true"> ↗</span>
            </AppLink>
          </div>
        </div>

        {/* Terminal-style installation command */}
        <div className="installation-terminal">
          <code>
            <span className="installation-prompt" aria-hidden="true">
              $
            </span>

            {installationCommand}
          </code>

          <CopyButton text={installationCommand} />
        </div>
      </Container>
    </section>
  )
}
