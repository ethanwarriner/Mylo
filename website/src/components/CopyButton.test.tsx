// @vitest-environment jsdom

// Import testing utilities
import { afterEach, describe, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'

// Import components and clipboard utility
import CopyButton from './CopyButton'
import CodeBlock from './CodeBlock'
import { copyToClipboard } from '../utils/clipboard'

// Simulate the clipboard utility during component testing
vi.mock('../utils/clipboard', () => ({
  copyToClipboard: vi.fn(),
}))

const mockCopy = vi.mocked(copyToClipboard)

// Reset the testing environment after each test
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  vi.resetAllMocks()
})

describe('Copy button', () => {
  it('displays the default copy label', () => {
    render(<CopyButton text="Mylo" />)

    expect(screen.getByRole('button', { name: 'Copy' })).toBeDefined()
  })

  it('copies the provided text when clicked', async () => {
    mockCopy.mockResolvedValue(true)

    render(<CopyButton text="python -m pip install mylo-ml" />)

    fireEvent.click(screen.getByRole('button'))

    await screen.findByRole('button', { name: 'Copied!' })

    expect(mockCopy).toHaveBeenCalledTimes(1)
    expect(mockCopy).toHaveBeenCalledWith('python -m pip install mylo-ml')
  })

  it('displays success feedback after copying', async () => {
    mockCopy.mockResolvedValue(true)

    render(<CopyButton text="Mylo" />)

    fireEvent.click(screen.getByRole('button'))

    const button = await screen.findByRole('button', { name: 'Copied!' })

    expect(button.getAttribute('data-status')).toBe('success')
  })

  it('displays error feedback when copying fails', async () => {
    mockCopy.mockResolvedValue(false)

    render(<CopyButton text="Mylo" />)

    fireEvent.click(screen.getByRole('button'))

    const button = await screen.findByRole('button', { name: 'Copy failed' })

    expect(button.getAttribute('data-status')).toBe('error')
  })

  it('resets after two seconds following success', async () => {
    vi.useFakeTimers()
    mockCopy.mockResolvedValue(true)

    render(<CopyButton text="Mylo" />)

    const button = screen.getByRole('button')

    await act(async () => {
      fireEvent.click(button)
    })

    expect(button.textContent).toBe('Copied!')

    act(() => {
      vi.advanceTimersByTime(2000)
    })

    expect(button.textContent).toBe('Copy')
  })

  it('resets after two seconds following failure', async () => {
    vi.useFakeTimers()
    mockCopy.mockResolvedValue(false)

    render(<CopyButton text="Mylo" />)

    const button = screen.getByRole('button')

    await act(async () => {
      fireEvent.click(button)
    })

    expect(button.textContent).toBe('Copy failed')

    act(() => {
      vi.advanceTimersByTime(2000)
    })

    expect(button.textContent).toBe('Copy')
  })

  it('prevents simultaneous copy operations', async () => {
    let resolveCopy!: (success: boolean) => void

    const pendingCopy = new Promise<boolean>((resolve) => {
      resolveCopy = resolve
    })

    mockCopy.mockReturnValue(pendingCopy)

    render(<CopyButton text="Mylo" />)

    const button = screen.getByRole('button')

    fireEvent.click(button)

    expect(button.textContent).toBe('Copying...')
    expect(button.getAttribute('aria-disabled')).toBe('true')

    fireEvent.click(button)

    expect(mockCopy).toHaveBeenCalledTimes(1)

    await act(async () => {
      resolveCopy(true)
      await pendingCopy
    })

    expect(button.textContent).toBe('Copied!')
  })

  it('provides accessible status announcements', () => {
    render(<CopyButton text="Mylo" />)

    const label = screen.getByText('Copy')

    expect(label.getAttribute('aria-live')).toBe('polite')
    expect(label.getAttribute('aria-atomic')).toBe('true')
  })

  it('allows retrying after a failed copy', async () => {
    mockCopy.mockResolvedValueOnce(false).mockResolvedValueOnce(true)

    render(<CopyButton text="Mylo" />)

    const button = screen.getByRole('button')

    fireEvent.click(button)

    await screen.findByRole('button', { name: 'Copy failed' })

    fireEvent.click(button)

    await screen.findByRole('button', { name: 'Copied!' })

    expect(mockCopy).toHaveBeenCalledTimes(2)
  })

  it('maintains independent copy buttons across code blocks', async () => {
    mockCopy.mockResolvedValue(true)

    render(
      <>
        <CodeBlock code="python -m pip install mylo-ml" language="bash" />
        <CodeBlock code="import mylo" language="python" />
      </>,
    )

    const buttons = screen.getAllByRole('button', { name: 'Copy' })

    fireEvent.click(buttons[0])

    await screen.findByRole('button', { name: 'Copied!' })

    expect(buttons[0].textContent).toBe('Copied!')
    expect(buttons[1].textContent).toBe('Copy')
    expect(mockCopy).toHaveBeenCalledWith('python -m pip install mylo-ml')
  })
})
