// Vite processes the SVG import and provides a URL that the browser can use to display the image
import mylo from '../assets/mylo.svg'
import './Logo.css'

interface LogoProps {
  width?: number
}

export default function Logo({ width = 144 }: LogoProps) {
  return <img className="mylo-logo" src={mylo} alt="Mylo" width={width} />
}
