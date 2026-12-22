// Import React hooks
import { useEffect, useRef, useState } from 'react'

// Import React Router navigation components
import { Link, NavLink, useLocation } from 'react-router'

// Import introduction animation utilities
import { shouldPlayIntro, markIntroPlayed } from '../utils/intro'

// Import navigation configuration
import { navigationLinks, externalLinks } from '../config/navigation'

// Import reusable interface components
import Logo from './Logo'
import ThemeToggle from './ThemeToggle'

// Import navigation styles
import './Navbar.css'

export default function Navbar() {
  // Retrieve the current website route
  const { pathname } = useLocation()

  // Determine whether to play the entrance animation on initial render
  const [playEntrance] = useState(() => shouldPlayIntro(pathname))

  // Record that the introduction has started for this browser session
  useEffect(() => {
    if (playEntrance) {
      markIntroPlayed()
    }
  }, [playEntrance])
  // Track whether the mobile navigation menu is open
  const [isMenuOpen, setIsMenuOpen] = useState(false)

  // Reference the mobile navigation toggle button
  const menuButtonRef = useRef<HTMLButtonElement>(null)

  // Toggle the mobile navigation menu
  function toggleMenu() {
    setIsMenuOpen((previousState) => !previousState)
  }

  // Close the mobile navigation menu
  function closeMenu() {
    setIsMenuOpen(false)
  }

  // Close the mobile menu when Escape is pressed
  useEffect(() => {
    if (!isMenuOpen) return

    function handleEscape(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        setIsMenuOpen(false)
        menuButtonRef.current?.focus()
      }
    }

    document.addEventListener('keydown', handleEscape)

    return () => {
      document.removeEventListener('keydown', handleEscape)
    }
  }, [isMenuOpen])

  // Close the mobile menu when switching to desktop dimensions
  useEffect(() => {
    // Ensure media query detection is available
    if (typeof window.matchMedia !== 'function') return

    const desktopQuery = window.matchMedia('(min-width: 48rem)')

    function handleScreenChange(event: MediaQueryListEvent) {
      if (event.matches) {
        setIsMenuOpen(false)
      }
    }

    desktopQuery.addEventListener('change', handleScreenChange)

    return () => {
      desktopQuery.removeEventListener('change', handleScreenChange)
    }
  }, [])

  return (
    <header className="navbar">
      <div className="navbar-container">
        {/* Mylo logo and homepage link */}
        <Link
          to="/"
          className="navbar-logo"
          aria-label="Mylo home"
          onClick={closeMenu}
        >
          <Logo width={128} animated playEntrance={playEntrance} />
        </Link>

        {/* Primary navigation */}
        <nav className="navbar-links" aria-label="Primary navigation">
          {navigationLinks.map(({ label, path }) => (
            <NavLink key={path} to={path} className="navbar-link">
              {label}
            </NavLink>
          ))}
        </nav>

        {/* External resources and website controls */}
        <div className="navbar-actions">
          <a href={externalLinks.github} className="navbar-link">
            GitHub
          </a>

          <ThemeToggle />

          {/* Mobile navigation toggle */}
          <button
            ref={menuButtonRef}
            type="button"
            className="navbar-menu-toggle"
            onClick={toggleMenu}
            aria-label={
              isMenuOpen ? 'Close navigation menu' : 'Open navigation menu'
            }
            aria-expanded={isMenuOpen}
            aria-controls="mobile-navigation"
          >
            <svg
              width="24"
              height="24"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              {isMenuOpen ? (
                <>
                  {/* Close icon */}
                  <path d="M6 6L18 18" />
                  <path d="M6 18L18 6" />
                </>
              ) : (
                <>
                  {/* Hamburger icon */}
                  <path d="M3 6H21" />
                  <path d="M3 12H21" />
                  <path d="M3 18H21" />
                </>
              )}
            </svg>
          </button>
        </div>
      </div>

      {/* Mobile navigation panel */}
      <nav
        id="mobile-navigation"
        className="navbar-mobile"
        aria-label="Mobile navigation"
        hidden={!isMenuOpen}
      >
        {navigationLinks.map(({ label, path }) => (
          <NavLink
            key={path}
            to={path}
            className="navbar-mobile-link"
            onClick={closeMenu}
          >
            {label}
          </NavLink>
        ))}

        {/* External project resources */}
        <a
          href={externalLinks.github}
          className="navbar-mobile-link"
          onClick={closeMenu}
        >
          GitHub
        </a>
      </nav>
    </header>
  )
}
