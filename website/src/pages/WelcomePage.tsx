import ProjectLinks from '../components/ProjectLinks'
import './WelcomePage.css'

export default function WelcomePage() {
  return (
    <main className="welcome">
      <h1>Mylo</h1>
      <p>A Python library for exploring how models make predictions.</p>
      <ProjectLinks />
    </main>
  )
}
