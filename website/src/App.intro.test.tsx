// @vitest-environment jsdom

// Import testing utilities
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import the application
import App from './App'

// Simulate browser motion preferences
function mockMotionPreference(reducedMotion: boolean) {
  vi.stubGlobal('matchMedia', (query: string) => ({
    matches: query === '(prefers-reduced-motion: reduce)' && reducedMotion,
    media: query,
    addEventListener: vi.fn(),
    removeEventListener: vi.fn(),
  }))
}

// Retrieve the Melody symbol inside the navbar
function getNavbarMelody() {
  const logo = screen.getByRole('link', { name: 'Mylo home' })
  const melody = logo.querySelector('.melody')

  if (!melody) {
    throw new Error('Navbar Melody symbol was not found')
  }

  return melody
}

// Prepare a fresh browser session
beforeEach(() => {
  window.sessionStorage.removeItem('mylo-intro-played')
  window.history.replaceState(null, '', '/#/')
  mockMotionPreference(false)
})

// Restore the testing environment
afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  window.sessionStorage.removeItem('mylo-intro-played')
  window.history.replaceState(null, '', '/')
})

describe('Melody introduction integration', () => {
  it('enables the entrance animation on the first homepage visit', () => {
    render(<App />)

    const melody = getNavbarMelody()

    expect(melody.classList.contains('melody-enter')).toBe(true)
  })

  it('records the introduction in session storage', () => {
    render(<App />)

    expect(window.sessionStorage.getItem('mylo-intro-played')).toBe('true')
  })

  it('skips the entrance animation for returning visitors', () => {
    window.sessionStorage.setItem('mylo-intro-played', 'true')

    render(<App />)

    const melody = getNavbarMelody()

    expect(melody.classList.contains('melody-enter')).toBe(false)
  })

  it('prevents replay after the application remounts', () => {
    render(<App />)

    cleanup()

    render(<App />)

    const melody = getNavbarMelody()

    expect(melody.classList.contains('melody-enter')).toBe(false)
  })

  it('skips the entrance animation on internal pages', () => {
    window.history.replaceState(null, '', '/#/learn')

    render(<App />)

    const melody = getNavbarMelody()

    expect(melody.classList.contains('melody-enter')).toBe(false)
  })

  it('respects reduced-motion preferences', () => {
    mockMotionPreference(true)

    render(<App />)

    const melody = getNavbarMelody()

    expect(melody.classList.contains('melody-enter')).toBe(false)
  })

  it('preserves the Melody element during internal navigation', async () => {
    const user = userEvent.setup()

    render(<App />)

    const originalMelody = getNavbarMelody()

    const navigation = within(
      screen.getByRole('navigation', { name: 'Primary navigation' }),
    )

    await user.click(navigation.getByRole('link', { name: 'Learn' }))

    expect(window.location.hash).toBe('#/learn')
    expect(getNavbarMelody()).toBe(originalMelody)

    await user.click(screen.getByRole('link', { name: 'Mylo home' }))

    expect(getNavbarMelody()).toBe(originalMelody)
  })

  it('prevents entrance animation when navigating home internally', async () => {
    const user = userEvent.setup()

    window.history.replaceState(null, '', '/#/learn')

    render(<App />)

    await user.click(screen.getByRole('link', { name: 'Mylo home' }))

    const melody = getNavbarMelody()

    expect(melody.classList.contains('melody-enter')).toBe(false)
  })

  it('renders all nine spectrum bars', () => {
    render(<App />)

    const melody = getNavbarMelody()

    expect(melody.querySelectorAll('.melody-bar')).toHaveLength(9)
  })

  it('renders all four circular points', () => {
    render(<App />)

    const melody = getNavbarMelody()

    expect(melody.querySelectorAll('.melody-point')).toHaveLength(4)
  })
})
