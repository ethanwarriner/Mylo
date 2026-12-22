// @vitest-environment jsdom

// Import testing utilities
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import React Router
import { MemoryRouter } from 'react-router'

// Import the navigation component
import Navbar from './Navbar'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

// Render the navbar within a simulated routing environment
function renderNavbar() {
  const user = userEvent.setup()

  render(
    <MemoryRouter>
      <Navbar />
    </MemoryRouter>,
  )

  const menuButton = screen.getByRole('button', {
    name: 'Open navigation menu',
  })

  return { user, menuButton }
}

describe('Navbar keyboard accessibility', () => {
  it('provides an accessible homepage link', () => {
    renderNavbar()

    const logo = screen.getByRole('link', { name: 'Mylo home' })

    expect(logo.getAttribute('href')).toBe('/')
  })

  it('provides an accessible primary navigation landmark', () => {
    renderNavbar()

    expect(
      screen.getByRole('navigation', {
        name: 'Primary navigation',
      }),
    ).toBeDefined()
  })

  it('keeps the mobile menu closed initially', () => {
    const { menuButton } = renderNavbar()

    expect(menuButton.getAttribute('aria-expanded')).toBe('false')

    expect(
      screen.queryByRole('navigation', {
        name: 'Mobile navigation',
      }),
    ).toBeNull()
  })

  it('opens the mobile menu using Enter', async () => {
    const { user, menuButton } = renderNavbar()

    menuButton.focus()

    await user.keyboard('{Enter}')

    expect(menuButton.getAttribute('aria-expanded')).toBe('true')

    expect(
      screen.getByRole('navigation', {
        name: 'Mobile navigation',
      }),
    ).toBeDefined()
  })

  it('opens the mobile menu using Space', async () => {
    const { user, menuButton } = renderNavbar()

    menuButton.focus()

    await user.keyboard(' ')

    expect(menuButton.getAttribute('aria-expanded')).toBe('true')
  })

  it('updates the menu button accessible name', async () => {
    const { user, menuButton } = renderNavbar()

    menuButton.focus()

    await user.keyboard('{Enter}')

    expect(
      screen.getByRole('button', {
        name: 'Close navigation menu',
      }),
    ).toBe(menuButton)
  })

  it('closes the mobile menu using Escape', async () => {
    const { user, menuButton } = renderNavbar()

    menuButton.focus()

    await user.keyboard('{Enter}')
    await user.keyboard('{Escape}')

    expect(menuButton.getAttribute('aria-expanded')).toBe('false')

    expect(
      screen.queryByRole('navigation', {
        name: 'Mobile navigation',
      }),
    ).toBeNull()
  })

  it('restores focus to the menu button after Escape', async () => {
    const { user, menuButton } = renderNavbar()

    menuButton.focus()

    await user.keyboard('{Enter}')

    const mobileMenu = screen.getByRole('navigation', {
      name: 'Mobile navigation',
    })

    const learnLink = within(mobileMenu).getByRole('link', {
      name: 'Learn',
    })

    learnLink.focus()

    expect(document.activeElement).toBe(learnLink)

    await user.keyboard('{Escape}')

    expect(document.activeElement).toBe(menuButton)
  })

  it('allows keyboard navigation into the mobile menu', async () => {
    const { user, menuButton } = renderNavbar()

    menuButton.focus()

    await user.keyboard('{Enter}')
    await user.tab()

    const mobileMenu = screen.getByRole('navigation', {
      name: 'Mobile navigation',
    })

    expect(document.activeElement).toBe(
      within(mobileMenu).getByRole('link', { name: 'Learn' }),
    )
  })

  it('closes the mobile menu after activating a link', async () => {
    const { user, menuButton } = renderNavbar()

    menuButton.focus()

    await user.keyboard('{Enter}')
    await user.tab()
    await user.keyboard('{Enter}')

    expect(menuButton.getAttribute('aria-expanded')).toBe('false')
  })
})
