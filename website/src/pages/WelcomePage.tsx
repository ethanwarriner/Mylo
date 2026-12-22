// Imports component containing GitHub and PyPI links
import ProjectLinks from '../components/ProjectLinks'

// Imports resuable logo component
import Logo from '../components/Logo'

// Loads the stylesheet associated with this page
import './WelcomePage.css'

// Import the theme selection utility
import ThemeToggle from '../components/ThemeToggle'

export default function WelcomePage() {
  return (
    <main className="welcome">
      <h1>
        <Logo width={352} />
      </h1>

      <p>A Python library for exploring how models make predictions.</p>

      <ProjectLinks />

      <ThemeToggle />
    </main>
  )
}
