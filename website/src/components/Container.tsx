// Import the type representing content React can render
import type { ReactNode } from 'react'

// Import container styles
import './Container.css'

// Define the supported container sizes
type ContainerSize = 'sm' | 'md' | 'lg' | 'xl' | '2xl'

// Define the properties supported by the Container component
interface ContainerProps {
  children: ReactNode
  size?: ContainerSize
  className?: string
}

export default function Container({
  children,
  size = 'xl',
  className = '',
}: ContainerProps) {
  return (
    <div className={`container container-${size} ${className}`.trim()}>
      {children}
    </div>
  )
}
