// Import reusable copy button
import CopyButton from './CopyButton'

// Import code block styles
import './CodeBlock.css'

// Define the properties supported by the CodeBlock component
interface CodeBlockProps {
  code: string
  language?: string
  filename?: string
}

export default function CodeBlock({
  code,
  language = 'python',
  filename,
}: CodeBlockProps) {
  return (
    <figure className="code-block">
      {/* Code block header */}
      <figcaption className="code-block-header">
        <span className="code-block-label">{filename ?? language}</span>

        {/* Copy the code to the clipboard */}
        <CopyButton text={code} />
      </figcaption>

      {/* Code content */}
      <pre className="code-block-content">
        <code className={`language-${language}`}>{code}</code>
      </pre>
    </figure>
  )
}
