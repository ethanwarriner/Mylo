// Import footer navigation and external resources
import { footerLinks, externalLinks } from '../config/navigation'

// Import reusable link component
import AppLink from './AppLink'

// Import footer styles
import './Footer.css'

export default function Footer() {
  // Retrieve the current year for the copyright notice
  const currentYear = new Date().getFullYear()

  return (
    <footer className="footer">
      <div className="footer-container">
        {/* Copyright notice */}
        <p className="footer-copyright">© {currentYear} Mylo</p>

        {/* Footer navigation */}
        <nav className="footer-links" aria-label="Footer navigation">
          {footerLinks.map(({ label, path }) => (
            <AppLink key={path} to={path} className="footer-link">
              {label}
            </AppLink>
          ))}

          {/* External project resources */}
          <AppLink href={externalLinks.github} className="footer-link">
            GitHub
          </AppLink>

          <AppLink href={externalLinks.pypi} className="footer-link">
            PyPI
          </AppLink>
        </nav>
      </div>
    </footer>
  )
}
