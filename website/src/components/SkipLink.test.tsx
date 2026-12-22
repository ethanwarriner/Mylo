// @vitest-environment jsdom

// Import testing utilities
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import the skip link component
import SkipLink from './SkipLink'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

// Simulate a page containing navigation and main content
function renderPage() {
  render(
    <>
      <SkipLink />

      <nav>
        <a href="/learn">Learn</a>
        <a href="/about">About</a>
      </nav>

      <main id="main-content" tabIndex={-1}>
        <h1>Mylo</h1>
        <button type="button">Get Started</button>
      </main>
    </>,
  )
}

describe('Skip link accessibility', () => {
  it('renders an accessible skip link', () => {
    renderPage()

    expect(screen.getByRole('link', { name: 'Skip to content' })).toBeDefined()
  })

  it('targets the main content', () => {
    renderPage()

    const link = screen.getByRole('link', {
      name: 'Skip to content',
    })

    expect(link.getAttribute('href')).toBe('#main-content')
  })

  it('receives keyboard focus first', async () => {
    const user = userEvent.setup()

    renderPage()

    await user.tab()

    expect(document.activeElement).toBe(
      screen.getByRole('link', { name: 'Skip to content' }),
    )
  })

  it('moves focus to the main content when Enter is pressed', async () => {
    const user = userEvent.setup()

    renderPage()

    await user.tab()
    await user.keyboard('{Enter}')

    expect(document.activeElement).toBe(screen.getByRole('main'))
  })

  it('bypasses navigation links', async () => {
    const user = userEvent.setup()

    renderPage()

    await user.tab()
    await user.keyboard('{Enter}')
    await user.tab()

    expect(document.activeElement).toBe(
      screen.getByRole('button', { name: 'Get Started' }),
    )
  })

  it('preserves the current URL when activated', async () => {
    const user = userEvent.setup()

    renderPage()

    const originalURL = window.location.href

    await user.tab()
    await user.keyboard('{Enter}')

    expect(window.location.href).toBe(originalURL)
  })

  it('supports normal navigation when skipped', async () => {
    const user = userEvent.setup()

    renderPage()

    await user.tab()
    await user.tab()

    expect(document.activeElement).toBe(
      screen.getByRole('link', { name: 'Learn' }),
    )
  })

  it('supports backwards keyboard navigation', async () => {
    const user = userEvent.setup()

    renderPage()

    await user.tab()
    await user.tab()
    await user.tab({ shift: true })

    expect(document.activeElement).toBe(
      screen.getByRole('link', { name: 'Skip to content' }),
    )
  })
})
