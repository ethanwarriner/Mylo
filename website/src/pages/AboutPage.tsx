// Import reusable interface components
import Container from '../components/Container'
import AppLink from '../components/AppLink'

// Import external project resources
import { externalLinks } from '../config/navigation'

// Import educational workspace illustration
import aboutWorkspace from '../assets/about-workspace.png'

// Import page-specific styles
import './AboutPage.css'

// Display Mylo's purpose, philosophy and development background
export default function AboutPage() {
  return (
    <main id="main-content" className="about-page" tabIndex={-1}>
      <Container size="xl" className="about-page__container">
        {/* Introduction and personal motivation */}
        <header className="about-page__hero">
          <div className="about-page__introduction">
            <p className="about-page__label">About Mylo</p>

            <h1>
              Why I built <span className="about-page__brand">Mylo</span>
            </h1>

            {/* Personal introduction */}
            <p className="about-page__personal-introduction">
              [Your personal introduction]
            </p>

            {/* Motivation behind creating Mylo */}
            <div className="about-page__story">
              <p>[Your motivation — paragraph one]</p>

              <p>[Your motivation — paragraph two]</p>
            </div>
          </div>

          {/* Educational workspace illustration */}
          <div className="about-page__illustration" aria-hidden="true">
            <img src={aboutWorkspace} alt="" width={1536} height={1024} />
          </div>
        </header>

        {/* Mylo's purpose and educational philosophy */}
        <div className="about-page__principles">
          {/* Project purpose */}
          <section
            className="about-page__principle"
            aria-labelledby="about-purpose-title"
          >
            <h2 id="about-purpose-title">What Mylo is for</h2>

            <p>[Your explanation of Mylo's purpose]</p>
          </section>

          {/* Educational philosophy */}
          <section
            className="about-page__principle"
            aria-labelledby="about-philosophy-title"
          >
            <h2 id="about-philosophy-title">My philosophy</h2>

            <p>[Your educational philosophy]</p>

            <p>[Your thoughts on mathematical understanding]</p>
          </section>
        </div>

        {/* Author and project information */}
        <div className="about-page__information">
          {/* Project author */}
          <section
            className="about-page__author"
            aria-labelledby="about-author-title"
          >
            <h2 id="about-author-title">Ethan Warriner</h2>

            <AppLink href="https://github.com/ethanwarriner">GitHub</AppLink>
          </section>

          {/* Development status and project resources */}
          <section
            className="about-page__project"
            aria-labelledby="about-project-title"
          >
            <h2 id="about-project-title">Project information</h2>

            <p>[Current development status]</p>

            <div className="about-page__resources">
              <AppLink href={externalLinks.github}>GitHub repository</AppLink>

              <AppLink href={externalLinks.pypi}>PyPI</AppLink>

              <span>MIT License</span>
            </div>
          </section>
        </div>
      </Container>
    </main>
  )
}
