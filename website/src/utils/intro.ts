// Storage key used to track the introduction during a browser session
const INTRO_STORAGE_KEY = 'mylo-intro-played'

// Determine whether the introduction should play
export function shouldPlayIntro(pathname: string): boolean {
  // Only play the introduction on the homepage
  if (pathname !== '/') {
    return false
  }

  // Ensure browser functionality is available
  if (typeof window === 'undefined') {
    return false
  }

  // Respect the user's reduced-motion preference
  if (
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  ) {
    return false
  }

  // Check whether the introduction has already played
  try {
    return window.sessionStorage.getItem(INTRO_STORAGE_KEY) !== 'true'
  } catch {
    // Keep the website functional when storage is unavailable
    return false
  }
}

// Record that the introduction has played during this session
export function markIntroPlayed(): void {
  try {
    window.sessionStorage.setItem(INTRO_STORAGE_KEY, 'true')
  } catch {
    // Storage may be unavailable due to browser privacy settings
  }
}
