import { useState } from 'react'
import { selectTheme, type Theme } from '../utils/theme'
import './ThemeToggle.css'

export default function ThemeToggle() {
  // Initialize the component with the currently applied theme
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.dataset.theme === 'light' ? 'light' : 'dark',
  )

  // Determine the opposite theme
  const nextTheme = theme === 'dark' ? 'light' : 'dark'

  // Apply, save and update the selected theme
  function handleToggle() {
    selectTheme(nextTheme)
    setTheme(nextTheme)
  }

  return (
    <button
      type="button"
      className="theme-toggle"
      onClick={handleToggle}
      aria-label={`Switch to ${nextTheme} mode`}
      title={`Switch to ${nextTheme} mode`}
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
        {theme === 'dark' ? (
          <>
            {/* Sun */}
            <circle cx="12" cy="12" r="4" />

            {/* Sun rays */}
            <path d="M12 2v2" />
            <path d="M12 20v2" />
            <path d="M2 12h2" />
            <path d="M20 12h2" />
            <path d="M4.93 4.93l1.41 1.41" />
            <path d="M17.66 17.66l1.41 1.41" />
            <path d="M4.93 19.07l1.41-1.41" />
            <path d="M17.66 6.34l1.41-1.41" />
          </>
        ) : (
          <>
            {/* Crescent moon */}
            <path d="M20.9 13.35A9 9 0 0 1 10.65 3.1a9 9 0 1 0 10.25 10.25Z" />
          </>
        )}
      </svg>
    </button>
  )
}
