// @vitest-environment jsdom

// Import testing utilities
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import React Router
import { MemoryRouter } from 'react-router'

// Import the installation component
import Installation from './Installation'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

// Render the installation section within a routing environment
function renderInstallation() {
  const user = userEvent.setup()

  render(
    <MemoryRouter>
      <Installation />
    </MemoryRouter>,
  )

  return user
}

describe('Installation section', () => {
  it('displays the installation heading', () => {
    renderInstallation()

    expect(
      screen.getByRole('heading', {
        level: 2,
        name: 'Install Mylo',
      }),
    ).toBeDefined()
  })

  it('displays the correct installation command', () => {
    renderInstallation()

    expect(screen.getByText('python -m pip install mylo-ml')).toBeDefined()
  })

  it('displays the terminal prompt', () => {
    renderInstallation()

    expect(screen.getByText('$')).toBeDefined()
  })

  it('provides a copy button', () => {
    renderInstallation()

    expect(screen.getByRole('button', { name: 'Copy' })).toBeDefined()
  })

  it('copies the installation command without the prompt', async () => {
    const user = renderInstallation()

    await user.click(screen.getByRole('button', { name: 'Copy' }))

    const clipboardText = await navigator.clipboard.readText()

    expect(clipboardText).toBe('python -m pip install mylo-ml')
  })

  it('displays feedback after copying', async () => {
    const user = renderInstallation()

    await user.click(screen.getByRole('button', { name: 'Copy' }))

    expect(await screen.findByRole('button', { name: 'Copied!' })).toBeDefined()
  })

  it('supports keyboard activation of the copy button', async () => {
    const user = renderInstallation()

    const button = screen.getByRole('button', { name: 'Copy' })

    button.focus()

    await user.keyboard('{Enter}')

    expect(await navigator.clipboard.readText()).toBe(
      'python -m pip install mylo-ml',
    )
  })

  it('links to the Getting Started page', () => {
    renderInstallation()

    const link = screen.getByRole('link', {
      name: 'Getting Started',
    })

    expect(link.getAttribute('href')).toBe('/getting-started')
  })

  it('links to the official PyPI package', () => {
    renderInstallation()

    const link = screen.getByRole('link', { name: 'PyPI' })

    expect(link.getAttribute('href')).toBe('https://pypi.org/project/mylo-ml/')
  })
})
