/*
 * This utility generates consistent internal navigation
 * paths for individual learning resources.
 */

// Generate a lesson path from its category and lesson identifiers
export function getLessonPath(categoryId: string, lessonId: string): string {
  return `/learn/${encodeURIComponent(categoryId)}/${encodeURIComponent(lessonId)}`
}
