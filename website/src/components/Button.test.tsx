// @vitest-environment jsdom

import { afterEach, describe, expect, it, vi } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

import Button from './Button'

// Remove rendered components after each test
afterEach(() => {
  cleanup()
})

describe('Button rendering', () => {
  it('renders the provided text', () => {
    render(<Button>Train Model</Button>)

    const button = screen.getByRole('button')

    expect(button.textContent).toBe('Train Model')
  })

  it('uses the primary variant by default', () => {
    render(<Button>Train Model</Button>)

    const button = screen.getByRole('button')

    expect(button.classList.contains('button-primary')).toBe(true)
  })

  it('supports the secondary variant', () => {
    render(<Button variant="secondary">Reset Model</Button>)

    const button = screen.getByRole('button')

    expect(button.classList.contains('button-secondary')).toBe(true)
  })

  it('preserves additional CSS classes', () => {
    render(<Button className="custom-button">Train Model</Button>)

    const button = screen.getByRole('button')

    expect(button.classList.contains('button-primary')).toBe(true)
    expect(button.classList.contains('custom-button')).toBe(true)
  })

  it('defaults to the button type', () => {
    render(<Button>Train Model</Button>)

    const button = screen.getByRole('button')

    expect(button.getAttribute('type')).toBe('button')
  })

  it('supports custom button types', () => {
    render(<Button type="submit">Submit</Button>)

    const button = screen.getByRole('button')

    expect(button.getAttribute('type')).toBe('submit')
  })

  it('supports nested elements', () => {
    render(
      <Button>
        <span>Train Model</span>
        <svg aria-hidden="true" />
      </Button>,
    )

    const button = screen.getByRole('button')

    expect(button.querySelector('svg')).not.toBeNull()
    expect(button.textContent).toBe('Train Model')
  })
})

describe('Button interactions', () => {
  it('calls the click handler when clicked', async () => {
    const user = userEvent.setup()
    const handleClick = vi.fn()

    render(<Button onClick={handleClick}>Train Model</Button>)

    await user.click(screen.getByRole('button'))

    expect(handleClick).toHaveBeenCalledTimes(1)
  })

  it('prevents interaction when disabled', async () => {
    const user = userEvent.setup()
    const handleClick = vi.fn()

    render(
      <Button disabled onClick={handleClick}>
        Train Model
      </Button>,
    )

    await user.click(screen.getByRole('button'))

    expect(handleClick).not.toHaveBeenCalled()
  })
})

describe('Button accessibility', () => {
  it('supports custom accessible names', () => {
    render(<Button aria-label="Start training">Train</Button>)

    const button = screen.getByRole('button', {
      name: 'Start training',
    })

    expect(button.getAttribute('aria-label')).toBe('Start training')
  })

  it('receives keyboard focus', async () => {
    const user = userEvent.setup()

    render(<Button>Train Model</Button>)

    await user.tab()

    expect(document.activeElement).toBe(screen.getByRole('button'))
  })

  it('supports keyboard activation with Enter', async () => {
    const user = userEvent.setup()
    const handleClick = vi.fn()

    render(<Button onClick={handleClick}>Train Model</Button>)

    await user.tab()
    await user.keyboard('{Enter}')

    expect(handleClick).toHaveBeenCalledTimes(1)
  })

  it('supports keyboard activation with Space', async () => {
    const user = userEvent.setup()
    const handleClick = vi.fn()

    render(<Button onClick={handleClick}>Train Model</Button>)

    await user.tab()
    await user.keyboard(' ')

    expect(handleClick).toHaveBeenCalledTimes(1)
  })
})
