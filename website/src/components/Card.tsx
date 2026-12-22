// Import native HTML div properties
import type { ComponentPropsWithoutRef } from 'react'

// Import reusable card styles
import './Card.css'

// Define the properties supported by the Card component
interface CardProps extends ComponentPropsWithoutRef<'div'> {
  variant?: 'default' | 'elevated' | 'outlined'
}

export default function Card({
  variant = 'default',
  className = '',
  children,
  ...props
}: CardProps) {
  return (
    <div className={`card card-${variant} ${className}`.trim()} {...props}>
      {children}
    </div>
  )
}
