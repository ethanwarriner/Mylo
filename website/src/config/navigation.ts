/*
 * This file defines the navigation destinations
 * displayed throughout the website.
 */

// Define the structure of an internal navigation link
export interface NavigationLink {
  label: string
  path: string
}

// Primary navigation destinations
export const navigationLinks: NavigationLink[] = [
  {
    label: 'Learn',
    path: '/learn',
  },
  {
    label: 'Playground',
    path: '/playground',
  },
  {
    label: 'API Reference',
    path: '/api',
  },
]

// Secondary navigation destinations displayed in the footer
export const footerLinks: NavigationLink[] = [
  {
    label: 'Getting Started',
    path: '/getting-started',
  },
  {
    label: 'About',
    path: '/about',
  },
]

// External project resources
export const externalLinks = {
  github: 'https://github.com/ethanwarriner/Mylo',
  pypi: 'https://pypi.org/project/mylo-ml/',
}
