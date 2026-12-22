// Import native HTML anchor properties
import type { ComponentPropsWithoutRef } from 'react'

// Import React Router's internal navigation component
import { Link } from 'react-router'

// Import reusable link styles
import './AppLink.css'

// Define properties shared by internal and external links
interface SharedLinkProps extends Omit<ComponentPropsWithoutRef<'a'>, 'href'> {
  variant?: 'text' | 'primary' | 'secondary'
}

// Define internal navigation properties
interface InternalLinkProps extends SharedLinkProps {
  to: string
  href?: never
}

// Define external navigation properties
interface ExternalLinkProps extends SharedLinkProps {
  href: string
  to?: never
}

// Allow either an internal or external link
type AppLinkProps = InternalLinkProps | ExternalLinkProps

export default function AppLink({
  to,
  href,
  variant = 'text',
  className = '',
  children,
  ...props
}: AppLinkProps) {
  // Determine the appearance of the link
  const variantClass =
    variant === 'text' ? 'app-link' : `button-${variant} button-link`

  // Combine default and custom CSS classes
  const classes = `${variantClass} ${className}`.trim()

  // Internal navigation
  if (to !== undefined) {
    return (
      <Link to={to} className={classes} {...props}>
        {children}
      </Link>
    )
  }

  // External navigation
  return (
    <a href={href} className={classes} {...props}>
      {children}
    </a>
  )
}
