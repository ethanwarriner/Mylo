// Import React state and effect management
import { useEffect, useState } from 'react'

// Import clipboard utility
import { copyToClipboard } from '../utils/clipboard'

// Import copy button styles
import './CopyButton.css'

// Define the possible states of the copy button
type CopyStatus = 'idle' | 'copying' | 'success' | 'error'

// Define the properties supported by the CopyButton component
interface CopyButtonProps {
  text: string
}

export default function CopyButton({ text }: CopyButtonProps) {
  // Track the current clipboard operation status
  const [status, setStatus] = useState<CopyStatus>('idle')

  // Copy the provided text to the clipboard
  async function handleCopy() {
    // Prevent multiple simultaneous copy operations
    if (status === 'copying') return

    setStatus('copying')

    const success = await copyToClipboard(text)

    setStatus(success ? 'success' : 'error')
  }

  // Reset the button two seconds after success or failure
  useEffect(() => {
    if (status !== 'success' && status !== 'error') return

    const timeout = window.setTimeout(() => {
      setStatus('idle')
    }, 2000)

    // Clean up the timer when the status changes or component unmounts
    return () => {
      window.clearTimeout(timeout)
    }
  }, [status])

  // Define the label displayed for each status
  const labels = {
    idle: 'Copy',
    copying: 'Copying...',
    success: 'Copied!',
    error: 'Copy failed',
  }

  return (
    <button
      type="button"
      className="copy-button"
      data-status={status}
      onClick={handleCopy}
      aria-disabled={status === 'copying'}
    >
      {/* Display an icon corresponding to the current status */}
      <svg
        width="16"
        height="16"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        {status === 'success' ? (
          // Checkmark icon
          <path d="M5 12l4 4L19 6" />
        ) : status === 'error' ? (
          // Error icon
          <>
            <path d="M6 6l12 12" />
            <path d="M18 6L6 18" />
          </>
        ) : (
          // Copy icon
          <>
            <rect x="8" y="8" width="13" height="13" rx="2" />
            <path d="M16 8V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h3" />
          </>
        )}
      </svg>

      {/* Announce clipboard status changes to screen readers */}
      <span aria-live="polite" aria-atomic="true">
        {labels[status]}
      </span>
    </button>
  )
}
