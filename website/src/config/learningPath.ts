/*
 * This file defines the learning categories and lessons
 * displayed throughout the Mylo learning resources.
 */

// Define properties shared by all lessons
interface BaseLesson {
  id: string
  title: string
  description: string
  duration?: number
}

// Available lessons must have a navigation destination
interface AvailableLesson extends BaseLesson {
  status: 'available'
  path: string
}

// Upcoming lessons cannot have a navigation destination
interface UpcomingLesson extends BaseLesson {
  status: 'upcoming'
  path?: never
}

// Define the supported lesson types
export type Lesson = AvailableLesson | UpcomingLesson

// Derive lesson availability from the supported lesson types
export type LessonStatus = Lesson['status']

// Define a category containing related lessons
export interface LearningCategory {
  id: string
  title: string
  description: string
  lessons: Lesson[]
}

// Define the recommended learning path
export const learningPath: LearningCategory[] = [
  {
    id: 'foundations',
    title: 'Foundations',
    description: 'Understand the fundamental concepts behind machine learning.',
    lessons: [
      {
        id: 'what-is-machine-learning',
        title: 'What is machine learning?',
        description:
          'Discover how machines learn patterns from examples and use them to make predictions.',
        status: 'upcoming',
      },
      {
        id: 'features-and-targets',
        title: 'Features and targets',
        description:
          'Understand the difference between the information a model receives and what it learns to predict.',
        status: 'upcoming',
      },
      {
        id: 'training-and-testing',
        title: 'Training and testing',
        description:
          'Explore how models learn from training data and how we evaluate them using unseen examples.',
        status: 'upcoming',
      },
    ],
  },
  {
    id: 'preparing-data',
    title: 'Preparing data',
    description:
      'Learn how to clean, transform and prepare data for machine learning.',
    lessons: [],
  },
  {
    id: 'regression',
    title: 'Regression',
    description:
      'Explore how models learn relationships between variables to predict numerical values.',
    lessons: [
      {
        id: 'linear-regression',
        title: 'Linear regression',
        description:
          'Discover how a model fits a straight line to data and uses it to make predictions.',
        status: 'upcoming',
      },
      {
        id: 'mean-squared-error',
        title: 'Mean squared error',
        description:
          'Understand how we measure the difference between predictions and actual values.',
        status: 'upcoming',
      },
      {
        id: 'gradient-descent',
        title: 'Gradient descent',
        description:
          'Follow how a model gradually adjusts its parameters to reduce its error.',
        status: 'upcoming',
      },
    ],
  },
  {
    id: 'classification',
    title: 'Classification',
    description: 'Learn how models assign examples to different classes.',
    lessons: [],
  },
  {
    id: 'evaluation',
    title: 'Evaluation',
    description:
      'Understand how to measure model performance and identify potential problems.',
    lessons: [],
  },
  {
    id: 'neural-networks',
    title: 'Neural networks',
    description:
      'Explore the building blocks of neural networks and introductory deep learning.',
    lessons: [],
  },
]
