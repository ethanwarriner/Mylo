// Import React's mouse event type
import type { MouseEvent } from 'react'

// Import skip link styles
import './SkipLink.css'

export default function SkipLink() {
  // Move keyboard focus directly to the main page content
  function handleSkip(event: MouseEvent<HTMLAnchorElement>) {
    // Prevent interference with React Router's hash-based navigation
    event.preventDefault()

    // Locate the main content of the current page
    const mainContent = document.getElementById('main-content')

    // Move keyboard focus to the main content if it exists
    mainContent?.focus()
  }

  return (
    <a href="#main-content" className="skip-link" onClick={handleSkip}>
      Skip to content
    </a>
  )
}
