// Supported website themes
export type Theme = 'light' | 'dark'

// Key used to store the user's theme preference
const THEME_STORAGE_KEY = 'mylo-theme'

// Detect the user's operating system colour preference
export function getSystemTheme(): Theme {
  // Fall back to dark mode if detection is unavailable
  if (
    typeof window === 'undefined' ||
    typeof window.matchMedia !== 'function'
  ) {
    return 'dark'
  }

  const prefersLight = window.matchMedia('(prefers-color-scheme: light)')

  return prefersLight.matches ? 'light' : 'dark'
}

// Apply the selected theme to the root HTML element
export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme
}

// Save the user's selected theme
export function saveTheme(theme: Theme): void {
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, theme)
  } catch {
    // Theme selection remains available when storage is unavailable
  }
}

// Retrieve the user's previously selected theme
export function getSavedTheme(): Theme | null {
  try {
    const theme = window.localStorage.getItem(THEME_STORAGE_KEY)

    if (theme === 'light' || theme === 'dark') {
      return theme
    }

    return null
  } catch {
    return null
  }
}

// Apply and remember a manually selected theme
export function selectTheme(theme: Theme): void {
  applyTheme(theme)
  saveTheme(theme)
}
