// @vitest-environment jsdom

import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import Card from './Card'
import Button from './Button'
import AppLink from './AppLink'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

describe('Card rendering', () => {
  it('renders the provided content', () => {
    render(<Card>Linear Regression</Card>)

    expect(screen.getByText('Linear Regression')).toBeTruthy()
  })

  it('applies the shared card class', () => {
    render(<Card data-testid="card">Content</Card>)

    const card = screen.getByTestId('card')

    expect(card.classList.contains('card')).toBe(true)
  })

  it('uses the default variant when none is provided', () => {
    render(<Card data-testid="card">Content</Card>)

    const card = screen.getByTestId('card')

    expect(card.classList.contains('card-default')).toBe(true)
  })

  it('supports the elevated variant', () => {
    render(
      <Card variant="elevated" data-testid="card">
        Content
      </Card>,
    )

    const card = screen.getByTestId('card')

    expect(card.classList.contains('card-elevated')).toBe(true)
  })

  it('supports the outlined variant', () => {
    render(
      <Card variant="outlined" data-testid="card">
        Content
      </Card>,
    )

    const card = screen.getByTestId('card')

    expect(card.classList.contains('card-outlined')).toBe(true)
  })
})

describe('Card properties', () => {
  it('preserves additional CSS classes', () => {
    render(
      <Card className="algorithm-card" data-testid="card">
        Content
      </Card>,
    )

    const card = screen.getByTestId('card')

    expect(card.classList.contains('card')).toBe(true)
    expect(card.classList.contains('card-default')).toBe(true)
    expect(card.classList.contains('algorithm-card')).toBe(true)
  })

  it('supports custom HTML attributes', () => {
    render(
      <Card id="regression" data-testid="card">
        Content
      </Card>,
    )

    const card = screen.getByTestId('card')

    expect(card.id).toBe('regression')
  })

  it('supports accessibility attributes', () => {
    render(
      <Card role="region" aria-label="Regression algorithms">
        Content
      </Card>,
    )

    const card = screen.getByRole('region', {
      name: 'Regression algorithms',
    })

    expect(card.textContent).toBe('Content')
  })
})

describe('Card composition', () => {
  it('supports headings and descriptions', () => {
    render(
      <Card data-testid="card">
        <h3>Linear Regression</h3>
        <p>Predict continuous values.</p>
      </Card>,
    )

    const card = within(screen.getByTestId('card'))

    expect(card.getByRole('heading').textContent).toBe('Linear Regression')
    expect(card.getByText('Predict continuous values.')).toBeTruthy()
  })

  it('supports reusable buttons', () => {
    render(
      <Card data-testid="card">
        <Button>Train Model</Button>
      </Card>,
    )

    const card = within(screen.getByTestId('card'))

    expect(card.getByRole('button').textContent).toBe('Train Model')
  })

  it('supports reusable navigation links', () => {
    render(
      <MemoryRouter>
        <Card data-testid="card">
          <AppLink to="/learn">Start Learning</AppLink>
        </Card>
      </MemoryRouter>,
    )

    const card = within(screen.getByTestId('card'))

    expect(card.getByRole('link').getAttribute('href')).toBe('/learn')
  })

  it('supports code blocks', () => {
    render(
      <Card data-testid="card">
        <pre>
          <code>model.train(X, y)</code>
        </pre>
      </Card>,
    )

    const card = within(screen.getByTestId('card'))

    expect(card.getByText('model.train(X, y)')).toBeTruthy()
  })
})
