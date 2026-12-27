// Import React hooks
import { useState } from 'react'

// Import reusable interface components
import Container from '../components/Container'
import LearningPath from '../components/LearningPath'
import LessonPreview from '../components/LessonPreview'
import AppLink from '../components/AppLink'
import Card from '../components/Card'

// Import learning resource configuration
import { learningPath } from '../config/learningPath'
import type { Lesson } from '../config/learningPath'

// Import page-specific styles
import './LearnPage.css'

// Find the first lesson in the learning path
const firstLesson =
  learningPath.find((category) => category.lessons.length > 0)?.lessons[0] ??
  null

// Display the machine learning educational resources
export default function LearnPage() {
  // Track the currently selected lesson
  const [selectedLesson, setSelectedLesson] = useState<Lesson | null>(
    firstLesson,
  )

  // Identify the category containing the selected lesson
  const selectedCategory = learningPath.find((category) =>
    category.lessons.some((lesson) => lesson.id === selectedLesson?.id),
  )

  return (
    <main id="main-content" className="learn-page" tabIndex={-1}>
      <Container size="xl" className="learn-page__container">
        {/* Learning resource introduction */}
        <header className="learn-page__header">
          <div className="learn-page__introduction">
            <h1>
              Learn with <span className="learn-page__brand">Mylo</span>
            </h1>

            <p>
              Follow the learning path or jump to a topic that interests you.
            </p>
          </div>
        </header>
        {/* Introduction to the first available walkthrough */}
        <Card className="learn-page__getting-started">
          <div className="learn-page__getting-started-content">
            <span className="learn-page__getting-started-label">
              Start here
            </span>

            <h2>Train your first model</h2>

            <p>
              Install Mylo, train a linear regression model and discover how it
              makes predictions.
            </p>
          </div>

          <AppLink to="/getting-started" variant="primary">
            Get started
            <svg
              xmlns="http://www.w3.org/2000/svg"
              width="20"
              height="20"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M5 12h14" />
              <path d="m12 5 7 7-7 7" />
            </svg>
          </AppLink>
        </Card>

        {/* Learning path and selected lesson preview */}
        <div className="learn-page__content">
          <LearningPath
            selectedLessonId={selectedLesson?.id ?? null}
            onSelectLesson={setSelectedLesson}
          />

          {/* Display the selected lesson */}
          {selectedLesson && selectedCategory && (
            <LessonPreview
              lesson={selectedLesson}
              category={selectedCategory}
            />
          )}
        </div>
      </Container>
    </main>
  )
}
