// Import the native HTML button properties
import type { ComponentPropsWithoutRef } from 'react'

// Define the properties supported by the Button component
interface ButtonProps extends ComponentPropsWithoutRef<'button'> {
  variant?: 'primary' | 'secondary'
}

export default function Button({
  variant = 'primary',
  type = 'button',
  className = '',
  children,
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={`button-${variant} ${className}`.trim()}
      {...props}
    >
      {children}
    </button>
  )
}
