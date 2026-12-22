// Import testing utilities
import { afterEach, describe, expect, it, vi } from 'vitest'

// Import clipboard utility
import { copyToClipboard } from './clipboard'

// Restore the original browser environment after each test
afterEach(() => {
  vi.unstubAllGlobals()
})

describe('Clipboard functionality', () => {
  it('copies text to the clipboard successfully', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)

    vi.stubGlobal('navigator', {
      clipboard: { writeText },
    })

    const result = await copyToClipboard('Hello Mylo')

    expect(result).toBe(true)
    expect(writeText).toHaveBeenCalledTimes(1)
    expect(writeText).toHaveBeenCalledWith('Hello Mylo')
  })

  it('preserves multiline code and indentation', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)

    vi.stubGlobal('navigator', {
      clipboard: { writeText },
    })

    const code = 'def predict(x):\n    return x * 2'

    const result = await copyToClipboard(code)

    expect(result).toBe(true)
    expect(writeText).toHaveBeenCalledWith(code)
  })

  it('supports empty strings', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)

    vi.stubGlobal('navigator', {
      clipboard: { writeText },
    })

    const result = await copyToClipboard('')

    expect(result).toBe(true)
    expect(writeText).toHaveBeenCalledWith('')
  })

  it('handles unavailable clipboard access', async () => {
    vi.stubGlobal('navigator', {})

    const result = await copyToClipboard('Mylo')

    expect(result).toBe(false)
  })

  it('handles an unavailable writeText method', async () => {
    vi.stubGlobal('navigator', {
      clipboard: {},
    })

    const result = await copyToClipboard('Mylo')

    expect(result).toBe(false)
  })

  it('handles rejected clipboard permissions', async () => {
    const writeText = vi.fn().mockRejectedValue(new Error('Permission denied'))

    vi.stubGlobal('navigator', {
      clipboard: { writeText },
    })

    const result = await copyToClipboard('Mylo')

    expect(result).toBe(false)
  })

  it('handles environments without navigator', async () => {
    vi.stubGlobal('navigator', undefined)

    const result = await copyToClipboard('Mylo')

    expect(result).toBe(false)
  })
})
