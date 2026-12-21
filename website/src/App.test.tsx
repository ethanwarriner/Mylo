/* This file contains automated frontend test */

/*
 * render - Renders a React component in the testing environment
 * screen - Allows us to search the rendered document
 * within - Restricts searches to a particular getElementById
 *
 * expect - Defines an assertion
 * test - Defines a test case
 */
import { render, screen, within } from '@testing-library/react'
import { expect, test } from 'vitest'
import App from './App'

test('shows the project and links to its source and Python package', () => {
  render(<App />)

  const page = within(screen.getByRole('main'))

  // Verify the main heading has the correct accessible name
  const heading = page.getByRole('heading', { level: 1, name: 'Mylo' })

  // Verify the logo appears inside the heading
  const logo = within(heading).getByRole('img', { name: 'Mylo' })

  expect(logo.getAttribute('alt')).toBe('Mylo')

  /* This performs three operations
   *
   * 1. Finds the link named GitHub
   * 2. Retrieves its href attribute
   * 3. Verifies that the URL matches the expected destination
   */
  expect(page.getByRole('link', { name: 'GitHub' }).getAttribute('href')).toBe(
    'https://github.com/ethanwarriner/Mylo',
  )
  expect(page.getByRole('link', { name: 'PyPI' }).getAttribute('href')).toBe(
    'https://pypi.org/project/mylo-ml/',
  )
})
