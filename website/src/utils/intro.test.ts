// @vitest-environment jsdom

// Import testing utilities
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

// Import introduction animation utilities
import { shouldPlayIntro, markIntroPlayed } from './intro'

// Prepare a fresh browser session before each test
beforeEach(() => {
  window.sessionStorage.removeItem('mylo-intro-played')

  // Simulate a user without reduced motion enabled
  vi.stubGlobal(
    'matchMedia',
    vi.fn().mockReturnValue({
      matches: false,
    }),
  )
})

// Restore the browser environment after each test
afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  window.sessionStorage.removeItem('mylo-intro-played')
})

describe('Introduction animation behaviour', () => {
  it('plays the introduction on the first homepage visit', () => {
    expect(shouldPlayIntro('/')).toBe(true)
  })

  it('records that the introduction has played', () => {
    markIntroPlayed()

    expect(window.sessionStorage.getItem('mylo-intro-played')).toBe('true')
  })

  it('prevents replay during the same browser session', () => {
    markIntroPlayed()

    expect(shouldPlayIntro('/')).toBe(false)
  })

  it('allows playback during a new browser session', () => {
    markIntroPlayed()

    window.sessionStorage.removeItem('mylo-intro-played')

    expect(shouldPlayIntro('/')).toBe(true)
  })

  it('skips the introduction on internal pages', () => {
    expect(shouldPlayIntro('/learn')).toBe(false)
    expect(shouldPlayIntro('/playground')).toBe(false)
    expect(shouldPlayIntro('/getting-started')).toBe(false)
    expect(shouldPlayIntro('/api')).toBe(false)
    expect(shouldPlayIntro('/about')).toBe(false)
  })

  it('skips the introduction on unknown routes', () => {
    expect(shouldPlayIntro('/invalid')).toBe(false)
  })

  it('respects reduced-motion preferences', () => {
    vi.stubGlobal(
      'matchMedia',
      vi.fn().mockReturnValue({
        matches: true,
      }),
    )

    expect(shouldPlayIntro('/')).toBe(false)
  })

  it('handles unavailable session storage when reading', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    expect(shouldPlayIntro('/')).toBe(false)
  })

  it('handles unavailable session storage when writing', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    expect(() => markIntroPlayed()).not.toThrow()
  })

  it('handles unavailable motion preference detection', () => {
    vi.stubGlobal('matchMedia', undefined)

    expect(shouldPlayIntro('/')).toBe(true)
  })
})
