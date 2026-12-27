// Import React utilities
import { useId } from 'react'
import type { ReactNode } from 'react'

// Import reusable interface components
import Card from './Card'
import AppLink from './AppLink'

// Import learning resource types
import type { Lesson, LearningCategory } from '../config/learningPath'

// Import lesson preview styles
import './LessonPreview.css'

// Define the properties supported by the lesson preview
interface LessonPreviewProps {
  lesson: Lesson
  category: LearningCategory
  illustration?: ReactNode
}

// Display a preview of the selected lesson
export default function LessonPreview({
  lesson,
  category,
  illustration,
}: LessonPreviewProps) {
  // Generate a unique heading identifier for accessibility
  const titleId = useId()

  // Determine the lesson's position within its category
  const lessonIndex = category.lessons.findIndex(
    (item) => item.id === lesson.id,
  )

  return (
    <Card
      className="lesson-preview"
      role="region"
      aria-labelledby={titleId}
      aria-live="polite"
      aria-atomic="true"
    >
      {/* Lesson category and metadata */}
      <div className="lesson-preview__metadata">
        <div className="lesson-preview__position">
          <span className="lesson-preview__category">{category.title}</span>

          {lessonIndex !== -1 && (
            <span className="lesson-preview__progress">
              Lesson {lessonIndex + 1} of {category.lessons.length}
            </span>
          )}
        </div>

        {/* Estimated reading time */}
        {lesson.duration !== undefined && (
          <span className="lesson-preview__duration">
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
              <circle cx="12" cy="12" r="9" />
              <path d="M12 7v5l3 2" />
            </svg>
            {lesson.duration} min
          </span>
        )}
      </div>

      {/* Lesson introduction */}
      <div className="lesson-preview__introduction">
        <h2 id={titleId} className="lesson-preview__title">
          {lesson.title}
        </h2>

        <p className="lesson-preview__description">{lesson.description}</p>
      </div>

      {/* Educational illustration */}
      {illustration && (
        <div className="lesson-preview__illustration">{illustration}</div>
      )}

      {/* Lesson availability and navigation */}
      <div className="lesson-preview__actions">
        {lesson.status === 'available' && lesson.path ? (
          <AppLink to={lesson.path} variant="primary">
            Start lesson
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
        ) : (
          <span className="lesson-preview__status">Coming soon</span>
        )}
      </div>
    </Card>
  )
}
