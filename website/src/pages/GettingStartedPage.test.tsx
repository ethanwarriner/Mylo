// @vitest-environment jsdom

// Import testing utilities
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import the application
import App from '../App'

// Open the Getting Started page before each test
beforeEach(() => {
  window.history.replaceState(null, '', '/#/getting-started')
})

// Reset the application after each test
afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/')
})

describe('Getting Started page', () => {
  it('displays the primary heading', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Getting Started',
      }),
    ).toBeDefined()
  })

  it('displays installation requirements', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', {
        level: 2,
        name: 'Requirements',
      }),
    ).toBeDefined()
  })

  it('documents the minimum Python version', () => {
    render(<App />)

    expect(screen.getByText(/Python 3\.11 or later/i)).toBeDefined()
  })

  it('provides Python and pip version checks', () => {
    render(<App />)

    expect(screen.getByText(/python --version/)).toBeDefined()
    expect(screen.getByText(/python -m pip --version/)).toBeDefined()
  })

  it('displays the standard installation command', () => {
    render(<App />)

    expect(screen.getByText('python -m pip install mylo-ml')).toBeDefined()
  })

  it('displays the optional pandas installation command', () => {
    render(<App />)

    expect(
      screen.getByText('python -m pip install "mylo-ml[pandas]"'),
    ).toBeDefined()
  })

  it('provides installation verification instructions', () => {
    render(<App />)

    expect(
      screen.getByRole('heading', {
        level: 2,
        name: 'Verify your installation',
      }),
    ).toBeDefined()

    expect(
      screen.getByText(/from importlib\.metadata import version/),
    ).toBeDefined()

    expect(screen.getByText(/version\('mylo-ml'\)/)).toBeDefined()
  })

  it('provides installation troubleshooting guidance', () => {
    render(<App />)

    expect(screen.getByText('ModuleNotFoundError')).toBeDefined()
  })

  it('demonstrates importing LinearRegression', () => {
    render(<App />)

    expect(
      screen.getByText(/from mylo\.regression import LinearRegression/),
    ).toBeDefined()
  })

  it('demonstrates training a linear regression model', () => {
    render(<App />)

    expect(
      screen.getByText(/model\.train\(X, y, solver="least_squares"\)/),
    ).toBeDefined()
  })

  it('demonstrates predicting an unseen value', () => {
    render(<App />)

    expect(screen.getByText(/model\.predict\(\[\[5\]\]\)/)).toBeDefined()
  })

  it('provides instructions for running the example', () => {
    render(<App />)

    expect(screen.getByText('python first_model.py')).toBeDefined()
  })

  it('displays the expected prediction', () => {
    render(<App />)

    expect(screen.getByText('Prediction: 11.0')).toBeDefined()
  })

  it('demonstrates prediction inspection', () => {
    render(<App />)

    expect(screen.getByText('model.explain([[5]])')).toBeDefined()
  })

  it('explains the mathematics behind the prediction', () => {
    render(<App />)

    expect(screen.getByText('2 × 5 + 1 = 11')).toBeDefined()
  })

  it('provides a link to the API Reference', () => {
    render(<App />)

    const page = within(screen.getByRole('main'))

    const link = page.getByRole('link', {
      name: 'Browse the API Reference',
    })

    expect(link.getAttribute('href')).toBe('#/api')
  })

  it('navigates to the API Reference', async () => {
    const user = userEvent.setup()

    render(<App />)

    const page = within(screen.getByRole('main'))

    await user.click(
      page.getByRole('link', {
        name: 'Browse the API Reference',
      }),
    )

    expect(
      await screen.findByRole('heading', {
        level: 1,
        name: 'API Reference',
      }),
    ).toBeDefined()
  })
})
