// Import React Router components
import { HashRouter, Routes, Route } from 'react-router'

// Import shared layouts
import PageLayout from './layouts/PageLayout'

// Import website pages
import HomePage from './pages/HomePage'
import GettingStartedPage from './pages/GettingStartedPage'
import LearnPage from './pages/LearnPage'
import PlaygroundPage from './pages/PlaygroundPage'
import ApiReferencePage from './pages/ApiReferencePage'
import AboutPage from './pages/AboutPage'
import NotFoundPage from './pages/NotFoundPage'

// Define the application's routes
export default function App() {
  return (
    <HashRouter>
      <Routes>
        {/* Shared website layout */}
        <Route element={<PageLayout />}>
          {/* Website destinations */}
          <Route index element={<HomePage />} />
          <Route path="getting-started" element={<GettingStartedPage />} />
          <Route path="learn" element={<LearnPage />} />
          <Route path="playground" element={<PlaygroundPage />} />
          <Route path="api" element={<ApiReferencePage />} />
          <Route path="about" element={<AboutPage />} />

          {/* Display the 404 page for unrecognized routes */}
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
    </HashRouter>
  )
}
