// @vitest-environment jsdom

// Import testing utilities
import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

// Import reusable container
import Container from './Container'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

describe('Container component', () => {
  it('renders its children', () => {
    render(
      <Container>
        <p>Hello Mylo</p>
      </Container>,
    )

    expect(screen.getByText('Hello Mylo')).toBeDefined()
  })

  it('applies the base container class', () => {
    const { container } = render(<Container>Content</Container>)

    expect(container.firstElementChild?.classList.contains('container')).toBe(
      true,
    )
  })

  it('uses the extra-large size by default', () => {
    const { container } = render(<Container>Content</Container>)

    expect(
      container.firstElementChild?.classList.contains('container-xl'),
    ).toBe(true)
  })

  // Test every supported container size
  const sizes = ['sm', 'md', 'lg', 'xl', '2xl'] as const

  for (const size of sizes) {
    it(`supports the ${size} container size`, () => {
      const { container } = render(<Container size={size}>Content</Container>)

      expect(
        container.firstElementChild?.classList.contains(`container-${size}`),
      ).toBe(true)
    })
  }

  it('supports additional CSS classes', () => {
    const { container } = render(
      <Container className="getting-started">Content</Container>,
    )

    expect(
      container.firstElementChild?.classList.contains('getting-started'),
    ).toBe(true)
  })

  it('supports multiple child elements', () => {
    render(
      <Container>
        <h1>Getting Started</h1>
        <p>Install Mylo using pip.</p>
      </Container>,
    )

    expect(screen.getByRole('heading')).toBeDefined()
    expect(screen.getByText('Install Mylo using pip.')).toBeDefined()
  })

  it('removes unnecessary whitespace from class names', () => {
    const { container } = render(<Container>Content</Container>)

    expect(container.firstElementChild?.className).toBe(
      'container container-xl',
    )
  })
})
