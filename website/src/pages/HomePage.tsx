// Imports component containing GitHub and PyPI links
import ProjectLinks from '../components/ProjectLinks'

// Imports resuable logo component
import Logo from '../components/Logo'

// Loads the stylesheet associated with this page
import './HomePage.css'

export default function HomePage() {
  return (
    <main id="main-content" tabIndex={-1} className="welcome">
      <h1>
        <Logo width={352} />
      </h1>

      <p>A Python library for exploring how models make predictions.</p>

      <ProjectLinks />
    </main>
  )
}
