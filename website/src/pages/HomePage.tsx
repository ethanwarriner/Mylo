// Import homepage sections
import HomeHero from '../components/HomeHero'
import Installation from '../components/Installation'
import Capabilities from '../components/Capabilities'
import ModelInspection from '../components/ModelInspection'
import LearningResources from '../components/LearningResources'

// Import homepage layout styles
import './HomePage.css'

export default function HomePage() {
  return (
    <main id="main-content" className="home-page" tabIndex={-1}>
      {/* Main introduction and regression visualization */}
      <HomeHero />

      {/* Python installation instructions */}
      <Installation />

      {/* Supported machine learning capabilities */}
      <Capabilities />

      <ModelInspection />

      <LearningResources />
    </main>
  )
}
