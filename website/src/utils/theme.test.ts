// @vitest-environment jsdom
/// <reference types="node" />
// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest'

import { getSavedTheme, getSystemTheme, selectTheme } from './theme'

import { runInNewContext } from 'node:vm'
import indexHtml from '../../index.html?raw'

// Simulate the operating system's colour preference
function mockSystemTheme(theme: 'light' | 'dark') {
  vi.stubGlobal(
    'matchMedia',
    vi.fn((query: string) => ({
      matches: query === `(prefers-color-scheme: ${theme})`,
    })),
  )
}

// Execute the actual theme initialization script from index.html
function runThemeInitialization() {
  const document = new DOMParser().parseFromString(indexHtml, 'text/html')

  const script = document.getElementById('theme-init')?.textContent

  if (!script) {
    throw new Error('Theme initialization script was not found.')
  }

  runInNewContext(script, {
    document,
    window,
    localStorage,
  })

  return document.documentElement.dataset.theme
}

// Restore the environment after each test
afterEach(() => {
  localStorage.clear()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  delete document.documentElement.dataset.theme
})

describe('Initial theme selection', () => {
  it('uses dark mode when the system prefers dark', () => {
    mockSystemTheme('dark')

    expect(getSavedTheme() ?? getSystemTheme()).toBe('dark')
  })

  it('uses light mode when the system prefers light', () => {
    mockSystemTheme('light')

    expect(getSavedTheme() ?? getSystemTheme()).toBe('light')
  })

  it('prioritizes saved light mode over system dark mode', () => {
    mockSystemTheme('dark')
    localStorage.setItem('mylo-theme', 'light')

    expect(getSavedTheme() ?? getSystemTheme()).toBe('light')
  })

  it('prioritizes saved dark mode over system light mode', () => {
    mockSystemTheme('light')
    localStorage.setItem('mylo-theme', 'dark')

    expect(getSavedTheme() ?? getSystemTheme()).toBe('dark')
  })

  it('ignores invalid saved preferences', () => {
    mockSystemTheme('light')
    localStorage.setItem('mylo-theme', 'invalid')

    expect(getSavedTheme() ?? getSystemTheme()).toBe('light')
  })

  it('defaults to dark mode when system detection is unavailable', () => {
    vi.stubGlobal('matchMedia', undefined)

    expect(getSavedTheme() ?? getSystemTheme()).toBe('dark')
  })
})

describe('HTML theme initialization', () => {
  it('applies the system dark theme before React initializes', () => {
    mockSystemTheme('dark')

    expect(runThemeInitialization()).toBe('dark')
  })

  it('applies the system light theme before React initializes', () => {
    mockSystemTheme('light')

    expect(runThemeInitialization()).toBe('light')
  })

  it('restores a saved light theme', () => {
    mockSystemTheme('dark')
    localStorage.setItem('mylo-theme', 'light')

    expect(runThemeInitialization()).toBe('light')
  })

  it('restores a saved dark theme', () => {
    mockSystemTheme('light')
    localStorage.setItem('mylo-theme', 'dark')

    expect(runThemeInitialization()).toBe('dark')
  })

  it('ignores an invalid saved theme', () => {
    mockSystemTheme('light')
    localStorage.setItem('mylo-theme', 'invalid')

    expect(runThemeInitialization()).toBe('light')
  })

  it('defaults to dark when system detection is unavailable', () => {
    vi.stubGlobal('matchMedia', undefined)

    expect(runThemeInitialization()).toBe('dark')
  })
})

describe('Theme preference persistence', () => {
  it('saves the light theme', () => {
    selectTheme('light')

    expect(localStorage.getItem('mylo-theme')).toBe('light')
    expect(getSavedTheme()).toBe('light')
  })

  it('saves the dark theme', () => {
    selectTheme('dark')

    expect(localStorage.getItem('mylo-theme')).toBe('dark')
    expect(getSavedTheme()).toBe('dark')
  })

  it('overwrites the previous theme preference', () => {
    selectTheme('light')
    selectTheme('dark')

    expect(getSavedTheme()).toBe('dark')
  })

  it('restores light mode during a subsequent initialization', () => {
    mockSystemTheme('dark')
    selectTheme('light')

    expect(runThemeInitialization()).toBe('light')
  })

  it('restores dark mode during a subsequent initialization', () => {
    mockSystemTheme('light')
    selectTheme('dark')

    expect(runThemeInitialization()).toBe('dark')
  })

  it('returns null when no preference exists', () => {
    expect(getSavedTheme()).toBeNull()
  })
})

describe('Unavailable browser storage', () => {
  it('returns null when reading storage fails', () => {
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    expect(getSavedTheme()).toBeNull()
  })

  it('falls back to the system preference when storage fails', () => {
    mockSystemTheme('light')

    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    expect(getSavedTheme() ?? getSystemTheme()).toBe('light')
  })

  it('allows theme selection when saving fails', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    expect(() => selectTheme('light')).not.toThrow()

    expect(document.documentElement.dataset.theme).toBe('light')
  })

  it('initializes the HTML theme when storage fails', () => {
    mockSystemTheme('light')

    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    expect(runThemeInitialization()).toBe('light')
  })

  it('defaults to dark when storage and system detection are unavailable', () => {
    vi.stubGlobal('matchMedia', undefined)

    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
      throw new Error('Storage unavailable')
    })

    expect(runThemeInitialization()).toBe('dark')
  })
})
