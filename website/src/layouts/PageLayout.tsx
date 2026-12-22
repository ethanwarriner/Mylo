// Import React hooks
import { useEffect, useState } from 'react'

// Import React Router components
import { Outlet, useLocation } from 'react-router'

// Import introduction animation utilities
import { shouldPlayIntro, markIntroPlayed } from '../utils/intro'

// Import shared website components
import Navbar from '../components/Navbar'
import Footer from '../components/Footer'
import SkipLink from '../components/SkipLink'

// Import shared layout styles
import './PageLayout.css'

// Shared layout for all website pages
export default function PageLayout() {
  // Retrieve the current navigation location
  const location = useLocation()

  // Determine whether the initial page should play the introduction
  const [introKey, setIntroKey] = useState<string | null>(() =>
    shouldPlayIntro(location.pathname) ? location.key : null,
  )

  // Prevent the introduction from replaying after internal navigation
  if (introKey !== null && introKey !== location.key) {
    setIntroKey(null)
  }

  // Share the entrance animation state across the website
  const playEntrance = introKey === location.key

  // Record the introduction and support keyboard-based skipping
  useEffect(() => {
    if (!playEntrance) return

    markIntroPlayed()

    // Allow visitors to immediately skip the introduction
    function handleEscape(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setIntroKey(null)
      }
    }

    document.addEventListener('keydown', handleEscape)

    return () => {
      document.removeEventListener('keydown', handleEscape)
    }
  }, [playEntrance])

  return (
    <div className={playEntrance ? 'page-layout hero-enter' : 'page-layout'}>
      {/* Allow keyboard users to bypass navigation */}
      <SkipLink />

      {/* Shared website navigation */}
      <Navbar playEntrance={playEntrance} />

      {/* Render the current page */}
      <Outlet />

      {/* Shared website footer */}
      <Footer />
    </div>
  )
}
