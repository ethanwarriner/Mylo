// @vitest-environment jsdom

import { afterEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'

import CodeBlock from './CodeBlock'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

describe('CodeBlock rendering', () => {
  it('renders the supplied code', () => {
    render(<CodeBlock code="print('Hello')" />)

    expect(screen.getByText("print('Hello')")).toBeTruthy()
  })

  it('uses Python as the default language', () => {
    render(<CodeBlock code="print(42)" />)

    expect(screen.getByText('python')).toBeTruthy()
  })

  it('supports custom programming languages', () => {
    render(<CodeBlock language="bash" code="pip install mylo-ml" />)

    expect(screen.getByText('bash')).toBeTruthy()
  })

  it('displays the filename when provided', () => {
    render(<CodeBlock filename="example.py" code="print(42)" />)

    expect(screen.getByText('example.py')).toBeTruthy()
  })

  it('prioritizes the filename over the language label', () => {
    render(
      <CodeBlock language="python" filename="example.py" code="print(42)" />,
    )

    expect(screen.getByText('example.py')).toBeTruthy()
    expect(screen.queryByText('python')).toBeNull()
  })
})

describe('CodeBlock formatting', () => {
  it('preserves multiline code and indentation', () => {
    const code = 'def predict():\n    return 42'

    const { container } = render(<CodeBlock code={code} />)

    expect(container.querySelector('code')?.textContent).toBe(code)
  })

  it('preserves blank lines', () => {
    const code = 'x = 10\n\ny = 20'

    const { container } = render(<CodeBlock code={code} />)

    expect(container.querySelector('code')?.textContent).toBe(code)
  })

  it('supports empty code blocks', () => {
    const { container } = render(<CodeBlock code="" />)

    expect(container.querySelector('code')?.textContent).toBe('')
  })

  it('applies the correct language class', () => {
    const { container } = render(
      <CodeBlock language="bash" code="pip install mylo-ml" />,
    )

    const code = container.querySelector('code')

    expect(code?.classList.contains('language-bash')).toBe(true)
  })
})

describe('CodeBlock structure', () => {
  it('renders a figure element', () => {
    render(<CodeBlock code="print(42)" />)

    expect(screen.getByRole('figure')).toBeTruthy()
  })

  it('renders a caption and preformatted code', () => {
    const { container } = render(<CodeBlock code="print(42)" />)

    expect(container.querySelector('figcaption')).not.toBeNull()
    expect(container.querySelector('pre > code')).not.toBeNull()
  })

  it('renders HTML characters as plain text', () => {
    const code = '<h1>Hello</h1>'

    const { container } = render(<CodeBlock code={code} />)

    expect(container.querySelector('code')?.textContent).toBe(code)
    expect(container.querySelector('h1')).toBeNull()
  })
})
