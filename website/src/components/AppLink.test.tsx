// @vitest-environment jsdom

import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Routes, Route } from 'react-router'

import AppLink from './AppLink'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

describe('Internal navigation', () => {
  it('renders the provided link text', () => {
    render(
      <MemoryRouter>
        <AppLink to="/learn">Learn</AppLink>
      </MemoryRouter>,
    )

    const link = screen.getByRole('link')

    expect(link.textContent).toBe('Learn')
  })

  it('assigns the correct internal destination', () => {
    render(
      <MemoryRouter>
        <AppLink to="/learn">Learn</AppLink>
      </MemoryRouter>,
    )

    const link = screen.getByRole('link')

    expect(link.getAttribute('href')).toBe('/learn')
  })

  it('navigates to the selected internal destination', async () => {
    const user = userEvent.setup()

    render(
      <MemoryRouter>
        <Routes>
          <Route path="/" element={<AppLink to="/learn">Learn</AppLink>} />
          <Route path="/learn" element={<h1>Learn</h1>} />
        </Routes>
      </MemoryRouter>,
    )

    await user.click(screen.getByRole('link'))

    const heading = await screen.findByRole('heading')

    expect(heading.textContent).toBe('Learn')
  })
})

describe('External navigation', () => {
  it('renders the correct external URL', () => {
    render(<AppLink href="https://github.com">GitHub</AppLink>)

    const link = screen.getByRole('link')

    expect(link.getAttribute('href')).toBe('https://github.com')
  })

  it('preserves external link attributes', () => {
    render(
      <AppLink
        href="https://github.com"
        target="_blank"
        rel="noopener noreferrer"
      >
        GitHub
      </AppLink>,
    )

    const link = screen.getByRole('link')

    expect(link.getAttribute('target')).toBe('_blank')
    expect(link.getAttribute('rel')).toBe('noopener noreferrer')
  })
})

describe('Link appearance', () => {
  it('uses the text variant by default', () => {
    render(<AppLink href="https://github.com">GitHub</AppLink>)

    const link = screen.getByRole('link')

    expect(link.classList.contains('app-link')).toBe(true)
  })

  it('supports the primary button variant', () => {
    render(
      <MemoryRouter>
        <AppLink to="/getting-started" variant="primary">
          Get Started
        </AppLink>
      </MemoryRouter>,
    )

    const link = screen.getByRole('link')

    expect(link.classList.contains('button-primary')).toBe(true)
    expect(link.classList.contains('button-link')).toBe(true)
  })

  it('supports the secondary button variant', () => {
    render(
      <MemoryRouter>
        <AppLink to="/playground" variant="secondary">
          Open Playground
        </AppLink>
      </MemoryRouter>,
    )

    const link = screen.getByRole('link')

    expect(link.classList.contains('button-secondary')).toBe(true)
    expect(link.classList.contains('button-link')).toBe(true)
  })

  it('preserves additional CSS classes', () => {
    render(
      <AppLink href="https://github.com" className="footer-link">
        GitHub
      </AppLink>,
    )

    const link = screen.getByRole('link')

    expect(link.classList.contains('app-link')).toBe(true)
    expect(link.classList.contains('footer-link')).toBe(true)
  })
})

describe('Link accessibility', () => {
  it('supports custom accessible names', () => {
    render(
      <AppLink href="https://github.com" aria-label="Visit GitHub">
        GitHub
      </AppLink>,
    )

    const link = screen.getByRole('link', {
      name: 'Visit GitHub',
    })

    expect(link.getAttribute('aria-label')).toBe('Visit GitHub')
  })

  it('receives keyboard focus', async () => {
    const user = userEvent.setup()

    render(<AppLink href="https://github.com">GitHub</AppLink>)

    await user.tab()

    expect(document.activeElement).toBe(screen.getByRole('link'))
  })

  it('supports keyboard navigation using Enter', async () => {
    const user = userEvent.setup()

    render(
      <MemoryRouter>
        <Routes>
          <Route path="/" element={<AppLink to="/about">About</AppLink>} />
          <Route path="/about" element={<h1>About</h1>} />
        </Routes>
      </MemoryRouter>,
    )

    await user.tab()
    await user.keyboard('{Enter}')

    const heading = await screen.findByRole('heading')

    expect(heading.textContent).toBe('About')
  })
})
