// Import the original static Mylo logo
import mylo from '../assets/mylo.svg'

// Import the animated Melody symbol
import Melody from './Melody'

// Import logo styles
import './Logo.css'

// Define the properties supported by the logo component
interface LogoProps {
  width?: number
  animated?: boolean
  playEntrance?: boolean
}

export default function Logo({
  width = 144,
  animated = false,
  playEntrance = true,
}: LogoProps) {
  // Preserve the original logo for static usage
  const logo = <img className="mylo-logo" src={mylo} alt="Mylo" width={width} />

  // Display the original static logo by default
  if (!animated) {
    return logo
  }

  // Combine the animated Melody symbol with the original wordmark
  return (
    <span className="mylo-logo-animated" style={{ width }}>
      {logo}

      <Melody className={playEntrance ? 'melody-enter' : ''} />
    </span>
  )
}
