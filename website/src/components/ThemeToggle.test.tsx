// @vitest-environment jsdom

import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'

import ThemeToggle from './ThemeToggle'
import { applyTheme } from '../utils/theme'
import userEvent from '@testing-library/user-event'

// Reset the environment after each test
afterEach(() => {
  cleanup()
  localStorage.clear()
  delete document.documentElement.dataset.theme
})

describe('Manual theme selection', () => {
  it('switches from dark mode to light mode', () => {
    applyTheme('dark')

    render(<ThemeToggle />)

    const button = screen.getByRole('button', {
      name: 'Switch to light mode',
    })

    fireEvent.click(button)

    expect(document.documentElement.dataset.theme).toBe('light')
  })

  it('saves the preference when the toggle is clicked', () => {
    applyTheme('dark')

    render(<ThemeToggle />)

    const button = screen.getByRole('button')

    fireEvent.click(button)

    expect(localStorage.getItem('mylo-theme')).toBe('light')

    fireEvent.click(button)

    expect(localStorage.getItem('mylo-theme')).toBe('dark')
  })

  it('switches from light mode to dark mode', () => {
    applyTheme('light')

    render(<ThemeToggle />)

    const button = screen.getByRole('button', {
      name: 'Switch to dark mode',
    })

    fireEvent.click(button)

    expect(document.documentElement.dataset.theme).toBe('dark')
  })

  it('updates the accessible name after switching themes', () => {
    applyTheme('dark')

    render(<ThemeToggle />)

    const button = screen.getByRole('button')

    expect(button.getAttribute('aria-label')).toBe('Switch to light mode')

    fireEvent.click(button)

    expect(button.getAttribute('aria-label')).toBe('Switch to dark mode')
  })

  it('supports repeated theme changes', () => {
    applyTheme('dark')

    render(<ThemeToggle />)

    const button = screen.getByRole('button')

    for (let i = 0; i < 10; i++) {
      fireEvent.click(button)

      const expectedTheme = i % 2 === 0 ? 'light' : 'dark'

      expect(document.documentElement.dataset.theme).toBe(expectedTheme)
    }
  })
})

describe('Keyboard accessibility', () => {
  it('allows the toggle to receive keyboard focus', async () => {
    const user = userEvent.setup()

    render(<ThemeToggle />)

    const button = screen.getByRole('button')

    await user.tab()

    expect(document.activeElement).toBe(button)
  })

  it('switches themes using Enter', async () => {
    const user = userEvent.setup()

    applyTheme('dark')

    render(<ThemeToggle />)

    await user.tab()
    await user.keyboard('{Enter}')

    expect(document.documentElement.dataset.theme).toBe('light')
  })

  it('switches themes using Space', async () => {
    const user = userEvent.setup()

    applyTheme('light')

    render(<ThemeToggle />)

    await user.tab()
    await user.keyboard(' ')

    expect(document.documentElement.dataset.theme).toBe('dark')
  })

  it('retains keyboard focus after switching themes', async () => {
    const user = userEvent.setup()

    render(<ThemeToggle />)

    const button = screen.getByRole('button')

    await user.tab()
    await user.keyboard('{Enter}')

    expect(document.activeElement).toBe(button)
  })
})
