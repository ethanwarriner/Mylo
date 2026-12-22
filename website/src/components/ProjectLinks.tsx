/* This component dynamically generates the GitHub and PyPI links */

// Import external project resources
import { externalLinks } from '../config/navigation'

// Import reusable link component
import AppLink from './AppLink'

// Define the external links displayed on the website
const links = [
  { label: 'GitHub', url: externalLinks.github },
  { label: 'PyPI', url: externalLinks.pypi },
]

export default function ProjectLinks() {
  return (
    <nav aria-label="Project links">
      {links.map(({ label, url }) => (
        <AppLink href={url} key={url}>
          {label} {/* External link indicator */}
          <svg
            aria-hidden="true"
            width="14"
            height="14"
            viewBox="0 0 16 16"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.7"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M3 13 13 3 M4 3h9v9" />
          </svg>
        </AppLink>
      ))}
    </nav>
  )
}
