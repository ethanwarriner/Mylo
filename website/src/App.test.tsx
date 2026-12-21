import { render, screen, within } from '@testing-library/react'
import { expect, test } from 'vitest'
import App from './App'

test('shows the project and links to its source and Python package', () => {
  render(<App />)
  const page = within(screen.getByRole('main'))
  expect(page.getByRole('heading', { level: 1 }).textContent).toBe('Mylo')
  expect(page.getByRole('link', { name: 'GitHub' }).getAttribute('href')).toBe(
    'https://github.com/ethanwarriner/Mylo',
  )
  expect(page.getByRole('link', { name: 'PyPI' }).getAttribute('href')).toBe(
    'https://pypi.org/project/mylo-ml/',
  )
})
