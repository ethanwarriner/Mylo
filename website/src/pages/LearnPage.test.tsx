// @vitest-environment jsdom

// Import testing utilities
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import the application
import App from '../App'

// Import the learning resource configuration
import { learningPath } from '../config/learningPath'

// Render the Learn page before each test
beforeEach(() => {
  window.history.replaceState(null, '', '/#/learn')

  render(<App />)
})

// Reset the application and browser URL after each test
afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/')
})

// Retrieve the learning path independently of the lesson preview
function getLearningPath() {
  return within(
    screen.getByRole('region', {
      name: 'Learning path',
    }),
  )
}

// Test the main Learn page content
describe('Learn page', () => {
  it('displays the primary heading', () => {
    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Learn with Mylo',
      }),
    ).toBeDefined()
  })

  it('displays the learning page introduction', () => {
    expect(
      screen.getByText(
        'Follow the learning path or jump to a topic that interests you.',
      ),
    ).toBeDefined()
  })

  it('displays the learning path heading', () => {
    expect(
      screen.getByRole('heading', {
        level: 2,
        name: 'Learning path',
      }),
    ).toBeDefined()
  })

  it('displays every configured learning category', () => {
    const path = getLearningPath()

    for (const category of learningPath) {
      expect(path.getByText(category.title)).toBeDefined()
    }
  })

  it('provides a focusable main content destination', () => {
    const main = screen.getByRole('main')

    expect(main.id).toBe('main-content')
    expect(main.getAttribute('tabindex')).toBe('-1')
  })
})

// Test the Getting Started recommendation
describe('Learn page Getting Started recommendation', () => {
  it('displays the recommended starting point', () => {
    expect(screen.getByText('Start here')).toBeDefined()

    expect(
      screen.getByRole('heading', {
        level: 2,
        name: 'Train your first model',
      }),
    ).toBeDefined()
  })

  it('links to the Getting Started page', () => {
    const main = within(screen.getByRole('main'))

    const link = main.getByRole('link', {
      name: 'Get started',
    })

    expect(link.getAttribute('href')).toBe('#/getting-started')
  })

  it('navigates to Getting Started when selected', async () => {
    const user = userEvent.setup()
    const main = within(screen.getByRole('main'))

    await user.click(main.getByRole('link', { name: 'Get started' }))

    expect(window.location.hash).toBe('#/getting-started')

    expect(
      screen.getByRole('heading', {
        level: 1,
        name: 'Getting Started',
      }),
    ).toBeDefined()
  })
})

// Test learning category interactions
describe('Learning path categories', () => {
  it('expands the Foundations category initially', () => {
    const path = getLearningPath()

    const category = path.getByText('Foundations').closest('details')

    expect(category?.open).toBe(true)
  })

  it('collapses the remaining categories initially', () => {
    const path = getLearningPath()

    for (const category of learningPath.slice(1)) {
      const details = path.getByText(category.title).closest('details')

      expect(details?.open).toBe(false)
    }
  })

  it('expands a collapsed category', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    const regression = path.getByText('Regression')

    await user.click(regression)

    expect(regression.closest('details')?.open).toBe(true)

    expect(
      path.getByRole('button', {
        name: /Linear regression/i,
      }),
    ).toBeDefined()
  })

  it('collapses an expanded category', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    const foundations = path.getByText('Foundations')

    await user.click(foundations)

    expect(foundations.closest('details')?.open).toBe(false)
  })

  it('allows multiple categories to remain expanded', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    await user.click(path.getByText('Regression'))

    expect(path.getByText('Foundations').closest('details')?.open).toBe(true)

    expect(path.getByText('Regression').closest('details')?.open).toBe(true)
  })

  it('displays a description for categories without lessons', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    await user.click(path.getByText('Preparing data'))

    expect(
      path.getByText(
        'Learn how to clean, transform and prepare data for machine learning.',
      ),
    ).toBeDefined()
  })
})

// Test lesson selection and preview updates
describe('Learn page lesson selection', () => {
  it('selects the first lesson initially', () => {
    const path = getLearningPath()

    expect(
      path.getByRole('button', {
        name: /What is machine learning/i,
        pressed: true,
      }),
    ).toBeDefined()
  })

  it('displays the initial lesson preview', () => {
    const preview = within(
      screen.getByRole('region', {
        name: 'What is machine learning?',
      }),
    )

    expect(preview.getByText('Foundations')).toBeDefined()
    expect(preview.getByText('Lesson 1 of 3')).toBeDefined()
  })

  it('updates the preview when another lesson is selected', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    await user.click(
      path.getByRole('button', {
        name: /Features and targets/i,
      }),
    )

    const preview = within(
      screen.getByRole('region', {
        name: 'Features and targets',
      }),
    )

    expect(preview.getByText('Lesson 2 of 3')).toBeDefined()

    expect(
      preview.getByText(
        'Understand the difference between the information a model receives and what it learns to predict.',
      ),
    ).toBeDefined()
  })

  it('updates the selected lesson indicator', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    await user.click(
      path.getByRole('button', {
        name: /Training and testing/i,
      }),
    )

    expect(
      path.getByRole('button', {
        name: /Training and testing/i,
        pressed: true,
      }),
    ).toBeDefined()

    expect(
      path.getByRole('button', {
        name: /What is machine learning/i,
        pressed: false,
      }),
    ).toBeDefined()
  })

  it('updates the preview when switching categories', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    await user.click(path.getByText('Regression'))

    await user.click(
      path.getByRole('button', {
        name: /Gradient descent/i,
      }),
    )

    const preview = within(
      screen.getByRole('region', {
        name: 'Gradient descent',
      }),
    )

    expect(preview.getByText('Regression')).toBeDefined()
    expect(preview.getByText('Lesson 3 of 3')).toBeDefined()
  })

  it('keeps the current route when previewing a lesson', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    await user.click(
      path.getByRole('button', {
        name: /Features and targets/i,
      }),
    )

    expect(window.location.hash).toBe('#/learn')
  })

  it('supports keyboard lesson selection', async () => {
    const user = userEvent.setup()
    const path = getLearningPath()

    const lesson = path.getByRole('button', {
      name: /Features and targets/i,
    })

    lesson.focus()

    await user.keyboard('{Enter}')

    expect(lesson.getAttribute('aria-pressed')).toBe('true')

    expect(
      screen.getByRole('region', {
        name: 'Features and targets',
      }),
    ).toBeDefined()
  })
})

// Test the current availability of educational content
describe('Learn page lesson availability', () => {
  it('displays the general upcoming lessons indicator', () => {
    const path = getLearningPath()

    expect(path.getByText('Lessons coming soon')).toBeDefined()
  })

  it('identifies upcoming lessons in the preview', () => {
    const preview = within(
      screen.getByRole('region', {
        name: 'What is machine learning?',
      }),
    )

    expect(preview.getByText('Coming soon')).toBeDefined()
  })

  it('does not offer navigation to unpublished lessons', () => {
    expect(
      screen.queryByRole('link', {
        name: 'Start lesson',
      }),
    ).toBeNull()
  })
})
