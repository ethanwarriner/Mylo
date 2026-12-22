/*
This file serves as the entry point for the React application.

It initializes React and tells it to display App
*/

// StrictMode performs additional checks during development to help identify potential problems
import { StrictMode } from 'react'

// Imports the function responsible for connecting React to the browser's DOM
import { createRoot } from 'react-dom/client'

// Imports the application's root component from App.tsx
import App from './App'

// Import theme utilities
import { applyTheme, getSavedTheme, getSystemTheme } from './utils/theme'

// Import locally hosted typography
import '@fontsource-variable/outfit'
import '@fontsource-variable/dm-sans'
import '@fontsource-variable/jetbrains-mono'

// Loads the global stylesheet
import './styles/global.css'

// Retrieve the theme established by index.html
const initialTheme = document.documentElement.dataset.theme

// Fall back to TypeScript initialization if no valid theme was applied
if (initialTheme !== 'light' && initialTheme !== 'dark') {
  applyTheme(getSavedTheme() ?? getSystemTheme())
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
