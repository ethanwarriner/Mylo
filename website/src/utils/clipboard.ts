// Copy text to the user's clipboard
export async function copyToClipboard(text: string): Promise<boolean> {
  try {
    // Ensure the Clipboard API is available
    if (
      typeof navigator === 'undefined' ||
      typeof navigator.clipboard?.writeText !== 'function'
    ) {
      return false
    }

    // Write the supplied text to the clipboard
    await navigator.clipboard.writeText(text)

    return true
  } catch {
    // Handle denied permissions or clipboard failures
    return false
  }
}
