/* This component dynamically generates the GitHub and PyPI links */

const links = [
  { label: 'GitHub', url: 'https://github.com/ethanwarriner/Mylo' },
  { label: 'PyPI', url: 'https://pypi.org/project/mylo-ml/' },
]

export default function ProjectLinks() {
  return (
    <nav aria-label="Project links">
      {links.map(({ label, url }) => (
        <a href={url} key={url}>
          {label}{' '}
          <svg
            aria-hidden="true"
            width="14"
            height="14"
            viewBox="0 0 16 16"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.7"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M3 13 13 3 M4 3h9v9" />
          </svg>
        </a>
      ))}
    </nav>
  )
}
