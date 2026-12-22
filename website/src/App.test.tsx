// @vitest-environment jsdom

// Import testing utilities
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import the application
import App from './App'

const heroHeading = 'Machine learning, step by step.'

// Locate the Playground link within a specific homepage section
function getPlaygroundLink(sectionName: string) {
  const section = screen.getByRole('region', { name: sectionName })
  return within(section).getByRole('link', { name: 'Open playground' })
}

// Start each test on the homepage
beforeEach(() => {
  window.history.replaceState(null, '', '/#/')
})

// Reset the application after each test
afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/')
  window.sessionStorage.removeItem('mylo-intro-played')
})

describe('Mylo homepage', () => {
  it('displays the primary heading', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: heroHeading,
      }),
    ).toBeDefined()
  })

  it('introduces Mylo as a Python library', () => {
    render(<App />)

    expect(screen.getByText(/Mylo is a Python library/i)).toBeDefined()
  })

  it('communicates the educational philosophy', () => {
    render(<App />)

    expect(screen.getByText(/follow the math/i)).toBeDefined()
  })

  it('provides a Getting Started link', () => {
    render(<App />)

    const link = screen.getByRole('link', { name: 'Get started' })

    expect(link.getAttribute('href')).toBe('#/getting-started')
  })

  it('links to the Playground from the hero and learning resources', () => {
    render(<App />)

    for (const sectionName of [heroHeading, 'Where to go next']) {
      const link = getPlaygroundLink(sectionName)

      expect(link.getAttribute('href')).toBe('#/playground')
    }
  })

  it('provides direct access to installation instructions', async () => {
    const user = userEvent.setup()

    render(<App />)

    await user.click(screen.getByRole('link', { name: 'Get started' }))

    expect(
      await screen.findByRole('heading', {
        level: 2,
        name: 'Installation',
      }),
    ).toBeDefined()

    expect(screen.getByText('python -m pip install mylo-ml')).toBeDefined()
  })

  it('navigates to the playground from the hero', async () => {
    const user = userEvent.setup()

    render(<App />)

    await user.click(getPlaygroundLink(heroHeading))

    expect(
      await screen.findByRole('heading', {
        level: 1,
        name: 'Playground',
      }),
    ).toBeDefined()
  })

  it('displays the regression visualization', () => {
    render(<App />)

    expect(
      screen.getByRole('img', {
        name: /linear regression graph/i,
      }),
    ).toBeDefined()
  })

  it('displays the Python implementation preview', () => {
    render(<App />)

    expect(screen.getByText('LinearRegression')).toBeDefined()
  })

  it('provides access to the GitHub repository', () => {
    render(<App />)

    const footer = within(screen.getByRole('contentinfo'))
    const link = footer.getByRole('link', { name: 'GitHub' })

    expect(link.getAttribute('href')).toBe(
      'https://github.com/ethanwarriner/Mylo',
    )
  })

  it('provides access to the Python package', () => {
    render(<App />)

    const footer = within(screen.getByRole('contentinfo'))
    const link = footer.getByRole('link', { name: 'PyPI' })

    expect(link.getAttribute('href')).toBe('https://pypi.org/project/mylo-ml/')
  })
})
