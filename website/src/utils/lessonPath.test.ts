// Import testing utilities
import { describe, expect, it } from 'vitest'

// Import the lesson navigation utility
import { getLessonPath } from './lessonPath'

// Test lesson path generation
describe('getLessonPath', () => {
  it('generates a foundations lesson path', () => {
    expect(getLessonPath('foundations', 'what-is-machine-learning')).toBe(
      '/learn/foundations/what-is-machine-learning',
    )
  })

  it('generates a regression lesson path', () => {
    expect(getLessonPath('regression', 'linear-regression')).toBe(
      '/learn/regression/linear-regression',
    )
  })

  it('generates a classification lesson path', () => {
    expect(getLessonPath('classification', 'logistic-regression')).toBe(
      '/learn/classification/logistic-regression',
    )
  })

  it('supports hyphenated category identifiers', () => {
    expect(getLessonPath('neural-networks', 'activation-functions')).toBe(
      '/learn/neural-networks/activation-functions',
    )
  })

  it('preserves numerical characters in lesson identifiers', () => {
    expect(getLessonPath('evaluation', 'r2-score')).toBe(
      '/learn/evaluation/r2-score',
    )
  })

  it('encodes spaces in category and lesson identifiers', () => {
    expect(getLessonPath('neural networks', 'fully connected')).toBe(
      '/learn/neural%20networks/fully%20connected',
    )
  })

  it('encodes forward slashes within identifiers', () => {
    expect(getLessonPath('models', 'training/testing')).toBe(
      '/learn/models/training%2Ftesting',
    )
  })

  it('encodes URL query and fragment characters', () => {
    expect(getLessonPath('regression', 'loss?type=mse#example')).toBe(
      '/learn/regression/loss%3Ftype%3Dmse%23example',
    )
  })

  it('generates paths without a hash router prefix', () => {
    const path = getLessonPath('regression', 'gradient-descent')

    expect(path.startsWith('/learn/')).toBe(true)
    expect(path).not.toContain('#')
  })

  it('produces consistent paths for identical identifiers', () => {
    const firstPath = getLessonPath('regression', 'linear-regression')
    const secondPath = getLessonPath('regression', 'linear-regression')

    expect(firstPath).toBe(secondPath)
  })
})
