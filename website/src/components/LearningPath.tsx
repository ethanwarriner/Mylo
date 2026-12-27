// Import learning resource configuration
import { learningPath } from '../config/learningPath'
import type { Lesson } from '../config/learningPath'

// Import learning path styles
import './LearningPath.css'

// Determine whether any lessons are available
const hasAvailableLessons = learningPath.some((category) =>
  category.lessons.some((lesson) => lesson.status === 'available'),
)

// Define the properties supported by the learning path
interface LearningPathProps {
  selectedLessonId: string | null
  onSelectLesson: (lesson: Lesson) => void
}

// Display the expandable learning categories and their lessons
export default function LearningPath({
  selectedLessonId,
  onSelectLesson,
}: LearningPathProps) {
  return (
    <section className="learning-path" aria-labelledby="learning-path-title">
      {/* Learning path heading and availability */}
      <div className="learning-path__header">
        <h2 id="learning-path-title">Learning path</h2>

        {!hasAvailableLessons && (
          <span className="learning-path__upcoming">Lessons coming soon</span>
        )}
      </div>

      {/* Ordered learning categories */}
      <ol className="learning-path__categories">
        {learningPath.map((category, index) => (
          <li
            key={category.id}
            className="learning-path__category"
            data-category={category.id}
          >
            {/* Category number */}
            <span className="learning-path__number" aria-hidden="true">
              {index + 1}
            </span>

            {/* Expandable category */}
            <details className="learning-path__details" open={index === 0}>
              <summary className="learning-path__summary">
                <span className="learning-path__category-title">
                  {category.title}
                </span>

                {/* Expansion indicator */}
                <svg
                  className="learning-path__chevron"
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
                  <path d="m6 9 6 6 6-6" />
                </svg>
              </summary>

              {/* Category lessons */}
              {category.lessons.length > 0 ? (
                <ul className="learning-path__lessons">
                  {category.lessons.map((lesson) => (
                    <li key={lesson.id}>
                      <button
                        type="button"
                        className="learning-path__lesson"
                        aria-pressed={selectedLessonId === lesson.id}
                        onClick={() => onSelectLesson(lesson)}
                      >
                        {/* Lesson title */}
                        <span className="learning-path__lesson-title">
                          {lesson.title}
                        </span>

                        {/* Upcoming lesson indicator */}
                        {hasAvailableLessons &&
                          lesson.status === 'upcoming' && (
                            <span className="learning-path__upcoming">
                              Coming soon
                            </span>
                          )}

                        {/* Available lesson duration */}
                        {lesson.status === 'available' &&
                          lesson.duration !== undefined && (
                            <span className="learning-path__duration">
                              {lesson.duration} min
                            </span>
                          )}
                      </button>
                    </li>
                  ))}
                </ul>
              ) : (
                /* Categories without scheduled lessons */
                <div className="learning-path__empty">
                  <p>{category.description}</p>
                  <span className="learning-path__upcoming">Coming soon</span>
                </div>
              )}
            </details>
          </li>
        ))}
      </ol>
    </section>
  )
}
