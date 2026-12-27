// @vitest-environment jsdom

// Import testing utilities
import { afterEach, describe, expect, it } from 'vitest'
import { act, cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import the application
import App from './App'

// Reset the application and URL after each test
afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/')
})

// Simulate opening a URL directly in the browser
function renderRoute(path: string) {
  window.history.replaceState(null, '', `/#${path}`)

  render(<App />)
}

// Simulate browser back and forward navigation
async function navigateHistory(direction: 'back' | 'forward') {
  await act(async () => {
    const navigationComplete = new Promise<void>((resolve) => {
      window.addEventListener('popstate', () => resolve(), {
        once: true,
      })
    })

    window.history[direction]()

    await navigationComplete
  })
}

// Test direct access to individual website pages
describe('Direct website navigation', () => {
  it('renders the homepage directly', () => {
    renderRoute('/')

    const page = within(screen.getByRole('main'))

    expect(
      page.getByRole('heading', {
        level: 1,
        name: 'Machine learning, step by step.',
      }),
    ).toBeDefined()
  })

  it('renders the Getting Started page directly', () => {
    renderRoute('/getting-started')

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Getting Started',
      }),
    ).toBeDefined()
  })

  it('renders the Learn page directly', () => {
    renderRoute('/learn')

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Learn with Mylo',
      }),
    ).toBeDefined()
  })

  it('renders the Playground page directly', () => {
    renderRoute('/playground')

    expect(
      screen.getByRole('heading', { level: 1, name: 'Playground' }),
    ).toBeDefined()
  })

  it('renders the API Reference page directly', () => {
    renderRoute('/api')

    expect(
      screen.getByRole('heading', { level: 1, name: 'API Reference' }),
    ).toBeDefined()
  })

  it('renders the About page directly', () => {
    renderRoute('/about')

    expect(
      screen.getByRole('heading', { level: 1, name: 'Why I built Mylo' }),
    ).toBeDefined()
  })

  it('renders the 404 page for unknown routes', () => {
    renderRoute('/this-page-does-not-exist')

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Page not found',
      }),
    ).toBeDefined()
  })

  it('preserves the shared navigation and footer', () => {
    renderRoute('/getting-started')

    expect(
      screen.getByRole('navigation', {
        name: 'Primary navigation',
      }),
    ).toBeDefined()

    expect(screen.getByRole('contentinfo')).toBeDefined()
  })

  it('restores the current route when the application remounts', () => {
    renderRoute('/getting-started')

    cleanup()

    render(<App />)

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Getting Started',
      }),
    ).toBeDefined()
  })
})

// Test browser history and navigation behaviour
describe('Browser history navigation', () => {
  it('returns to the previous page using browser back', async () => {
    const user = userEvent.setup()

    renderRoute('/learn')

    const navigation = within(
      screen.getByRole('navigation', { name: 'Primary navigation' }),
    )

    await user.click(navigation.getByRole('link', { name: 'Playground' }))

    expect(window.location.hash).toBe('#/playground')

    await navigateHistory('back')

    expect(window.location.hash).toBe('#/learn')

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Learn with Mylo',
      }),
    ).toBeDefined()
  })

  it('restores the next page using browser forward', async () => {
    const user = userEvent.setup()

    renderRoute('/learn')

    const navigation = within(
      screen.getByRole('navigation', { name: 'Primary navigation' }),
    )

    await user.click(navigation.getByRole('link', { name: 'Playground' }))

    await navigateHistory('back')
    await navigateHistory('forward')

    expect(window.location.hash).toBe('#/playground')

    expect(
      screen.getByRole('heading', { level: 1, name: 'Playground' }),
    ).toBeDefined()
  })

  it('supports multiple consecutive history changes', async () => {
    const user = userEvent.setup()

    renderRoute('/')

    const navigation = within(
      screen.getByRole('navigation', { name: 'Primary navigation' }),
    )

    // Navigate through multiple pages
    await user.click(navigation.getByRole('link', { name: 'Learn' }))
    await user.click(navigation.getByRole('link', { name: 'Playground' }))
    await user.click(navigation.getByRole('link', { name: 'API Reference' }))

    expect(window.location.hash).toBe('#/api')

    // Navigate backwards through browser history
    await navigateHistory('back')
    expect(window.location.hash).toBe('#/playground')

    await navigateHistory('back')
    expect(window.location.hash).toBe('#/learn')

    // Navigate forwards through browser history
    await navigateHistory('forward')
    expect(window.location.hash).toBe('#/playground')

    await navigateHistory('forward')
    expect(window.location.hash).toBe('#/api')
  })

  it('updates active navigation indicators after going back', async () => {
    const user = userEvent.setup()

    renderRoute('/learn')

    const navigation = within(
      screen.getByRole('navigation', { name: 'Primary navigation' }),
    )

    const learnLink = navigation.getByRole('link', { name: 'Learn' })

    const playgroundLink = navigation.getByRole('link', {
      name: 'Playground',
    })

    await user.click(playgroundLink)

    expect(playgroundLink.getAttribute('aria-current')).toBe('page')

    await navigateHistory('back')

    expect(learnLink.getAttribute('aria-current')).toBe('page')
    expect(playgroundLink.getAttribute('aria-current')).toBeNull()
  })
})
