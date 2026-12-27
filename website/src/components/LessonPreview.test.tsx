// @vitest-environment jsdom

// Import testing utilities
import { afterEach, beforeEach, describe, expect, it } from 'vitest'
import { cleanup, render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'

// Import React Router
import { HashRouter } from 'react-router'

// Import the lesson preview component
import LessonPreview from './LessonPreview'

// Import learning resource types and navigation utilities
import type { Lesson, LearningCategory } from '../config/learningPath'
import { getLessonPath } from '../utils/lessonPath'

// Define an available lesson for testing
const availableLesson: Lesson = {
  id: 'linear-regression',
  title: 'Linear regression',
  description: 'Learn how a straight line can predict numerical values.',
  status: 'available',
  duration: 15,
  path: getLessonPath('regression', 'linear-regression'),
}

// Define an upcoming lesson for testing
const upcomingLesson: Lesson = {
  id: 'gradient-descent',
  title: 'Gradient descent',
  description: 'Discover how a model gradually reduces its error.',
  status: 'upcoming',
}

// Group the sample lessons into a learning category
const category: LearningCategory = {
  id: 'regression',
  title: 'Regression',
  description: 'Explore numerical prediction models.',
  lessons: [availableLesson, upcomingLesson],
}

// Render a lesson preview within the application's router type
function renderPreview(lesson: Lesson) {
  return render(
    <HashRouter>
      <LessonPreview lesson={lesson} category={category} />
    </HashRouter>,
  )
}

// Start each test on the Learn page
beforeEach(() => {
  window.history.replaceState(null, '', '/#/learn')
})

// Reset the component and browser URL after each test
afterEach(() => {
  cleanup()
  window.history.replaceState(null, '', '/')
})

// Test shared lesson preview content
describe('LessonPreview', () => {
  it('displays the lesson title as a secondary heading', () => {
    renderPreview(availableLesson)

    expect(
      screen.getByRole('heading', {
        level: 2,
        name: 'Linear regression',
      }),
    ).toBeDefined()
  })

  it('displays the lesson description', () => {
    renderPreview(availableLesson)

    expect(screen.getByText(availableLesson.description)).toBeDefined()
  })

  it('displays the learning category', () => {
    renderPreview(availableLesson)

    expect(screen.getByText('Regression')).toBeDefined()
  })

  it('displays the correct position for the first lesson', () => {
    renderPreview(availableLesson)

    expect(screen.getByText('Lesson 1 of 2')).toBeDefined()
  })

  it('displays the correct position for the second lesson', () => {
    renderPreview(upcomingLesson)

    expect(screen.getByText('Lesson 2 of 2')).toBeDefined()
  })

  it('displays the estimated reading time when provided', () => {
    renderPreview(availableLesson)

    expect(screen.getByText('15 min')).toBeDefined()
  })

  it('omits reading time when no duration is provided', () => {
    renderPreview(upcomingLesson)

    expect(screen.queryByText(/\d+\s*min$/)).toBeNull()
  })

  it('renders an educational illustration when provided', () => {
    render(
      <HashRouter>
        <LessonPreview
          lesson={availableLesson}
          category={category}
          illustration={<svg role="img" aria-label="Linear regression graph" />}
        />
      </HashRouter>,
    )

    expect(
      screen.getByRole('img', {
        name: 'Linear regression graph',
      }),
    ).toBeDefined()
  })
})

// Test lesson availability and navigation
describe('LessonPreview navigation', () => {
  it('displays a start lesson link for available lessons', () => {
    renderPreview(availableLesson)

    expect(screen.getByRole('link', { name: 'Start lesson' })).toBeDefined()
  })

  it('generates the correct destination for an available lesson', () => {
    renderPreview(availableLesson)

    const link = screen.getByRole('link', {
      name: 'Start lesson',
    })

    expect(link.getAttribute('href')).toBe(
      '#/learn/regression/linear-regression',
    )
  })

  it('navigates to an available lesson when selected', async () => {
    const user = userEvent.setup()

    renderPreview(availableLesson)

    await user.click(screen.getByRole('link', { name: 'Start lesson' }))

    expect(window.location.hash).toBe('#/learn/regression/linear-regression')
  })

  it('does not display an upcoming indicator for available lessons', () => {
    renderPreview(availableLesson)

    expect(screen.queryByText('Coming soon')).toBeNull()
  })

  it('displays an upcoming indicator for upcoming lessons', () => {
    renderPreview(upcomingLesson)

    expect(screen.getByText('Coming soon')).toBeDefined()
  })

  it('prevents navigation to upcoming lessons', () => {
    renderPreview(upcomingLesson)

    expect(screen.queryByRole('link', { name: 'Start lesson' })).toBeNull()
  })
})

// Test accessibility
describe('LessonPreview accessibility', () => {
  it('provides an accessible region named after the lesson', () => {
    renderPreview(availableLesson)

    expect(
      screen.getByRole('region', {
        name: 'Linear regression',
      }),
    ).toBeDefined()
  })

  it('announces lesson preview updates politely', () => {
    renderPreview(availableLesson)

    const preview = screen.getByRole('region', {
      name: 'Linear regression',
    })

    expect(preview.getAttribute('aria-live')).toBe('polite')
    expect(preview.getAttribute('aria-atomic')).toBe('true')
  })
})
