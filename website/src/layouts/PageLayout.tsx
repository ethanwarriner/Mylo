// Import the placeholder for the currently matched route
import { Outlet } from 'react-router'

// Import shared website components
import Navbar from '../components/Navbar'
import Footer from '../components/Footer'

// Import shared layout styles
import './PageLayout.css'

// Import keyboard accessibility shortcut
import SkipLink from '../components/SkipLink'

// Shared layout for all website pages
export default function PageLayout() {
  return (
    <div className="page-layout">
      {/* Allow keyboard users to bypass navigation */}
      <SkipLink />

      {/* Shared website navigation */}
      <Navbar />

      {/* Render the current page */}
      <Outlet />

      {/* Shared website footer */}
      <Footer />
    </div>
  )
}
