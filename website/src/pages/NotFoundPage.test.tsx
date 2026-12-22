// @vitest-environment jsdom

// Import testing utilities
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

// Import React Router's in-memory router
import { MemoryRouter } from 'react-router'

// Import the page being tested
import NotFoundPage from './NotFoundPage'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

// Render the page within a simulated routing environment
function renderNotFoundPage() {
  render(
    <MemoryRouter>
      <NotFoundPage />
    </MemoryRouter>,
  )
}

describe('Page not found', () => {
  it('displays the 404 error code', () => {
    renderNotFoundPage()

    expect(screen.getByText('404')).toBeDefined()
  })

  it('displays the correct page heading', () => {
    renderNotFoundPage()

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Page not found',
      }),
    ).toBeDefined()
  })

  it('provides an explanation for the missing page', () => {
    renderNotFoundPage()

    expect(screen.getByText(/doesn't exist/i)).toBeDefined()
  })

  it('provides a link to the homepage', () => {
    renderNotFoundPage()

    const link = screen.getByRole('link', { name: 'Return home' })

    expect(link.getAttribute('href')).toBe('/')
  })

  it('provides a link to Getting Started', () => {
    renderNotFoundPage()

    const link = screen.getByRole('link', { name: 'Getting Started' })

    expect(link.getAttribute('href')).toBe('/getting-started')
  })

  it('provides a main content landmark', () => {
    renderNotFoundPage()

    expect(screen.getByRole('main')).toBeDefined()
  })
})
