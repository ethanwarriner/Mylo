# Mylo Design System

Mylo's design system establishes a consistent visual identity across
the website, documentation and interactive learning experiences.

The interface should feel welcoming, approachable and educational
while maintaining clarity and accessibility.

## Stylesheet structure

| File                       | Responsibility                             |
| -------------------------- | ------------------------------------------ |
| `src/styles/variables.css` | Design variables and theme definitions     |
| `src/styles/global.css`    | Global styles and typography               |
| `src/styles/math.css`      | Mathematical presentation and highlighting |

Components should reuse existing CSS variables wherever possible.

## Colour system

### Melody spectrum

Mylo's colour palette is derived from its logo, Melody.

| Colour | Hex       | Variable         |
| ------ | --------- | ---------------- |
| Coral  | `#FC5269` | `--color-coral`  |
| Orange | `#FC8940` | `--color-orange` |
| Yellow | `#FDC743` | `--color-yellow` |
| Pink   | `#F2719A` | `--color-pink`   |
| Purple | `#BB84D9` | `--color-purple` |
| Teal   | `#32DACF` | `--color-teal`   |

Purple is the primary brand colour.
Teal is the secondary brand colour.

### Semantic colours

Use semantic colour variables when styling interface elements.

```css
.card {
  background-color: var(--color-surface);
  color: var(--color-text-primary);
  border: 1px solid var(--color-border);
}
```

Semantic variables describe the purpose of a colour and allow
its appearance to change between themes.

### Themes

Dark mode is the default theme.

Light mode is enabled by applying the `data-theme="light"`
attribute to the root HTML element.

Both themes use the same semantic variable names.

## Typography

### Font families

| Purpose  | Font           | Variable         |
| -------- | -------------- | ---------------- |
| Headings | Outfit         | `--font-heading` |
| Body     | DM Sans        | `--font-body`    |
| Code     | JetBrains Mono | `--font-mono`    |

All fonts are hosted locally through Fontsource.

Programming ligatures are disabled to preserve the appearance
of individual programming operators.

### Font weights

| Weight | Purpose               |
| ------ | --------------------- |
| 400    | Body text             |
| 500    | Navigation and labels |
| 600    | Buttons and emphasis  |
| 700    | Headings              |
| 800    | Display headings      |

### Line heights

| Variable                | Value | Purpose             |
| ----------------------- | ----- | ------------------- |
| `--line-height-tight`   | 1.15  | Large headings      |
| `--line-height-snug`    | 1.3   | Smaller headings    |
| `--line-height-normal`  | 1.5   | General text        |
| `--line-height-relaxed` | 1.7   | Educational content |
| `--line-height-code`    | 1.6   | Code blocks         |

### Heading hierarchy

Use heading levels according to the structure of the document.

| Heading | Purpose            |
| ------- | ------------------ |
| H1      | Page title         |
| H2      | Major section      |
| H3      | Subsection         |
| H4      | Individual concept |
| H5      | Smaller subsection |
| H6      | Minor heading      |

Heading sizes adapt to mobile, tablet and desktop layouts.

## Layout

### Spacing

Mylo uses a spacing scale based on increments of `0.25rem`.

Use the `--space-*` variables for margins, padding and gaps.

```css
.card {
  padding: var(--space-6);
  gap: var(--space-4);
  margin-bottom: var(--space-8);
}
```

### Border radii

| Variable          | Purpose                  |
| ----------------- | ------------------------ |
| `--radius-xs`     | Inline code and labels   |
| `--radius-sm`     | Inputs and small buttons |
| `--radius-md`     | Buttons and code blocks  |
| `--radius-lg`     | Cards                    |
| `--radius-xl`     | Interactive panels       |
| `--radius-2xl`    | Large feature sections   |
| `--radius-full`   | Pills and badges         |
| `--radius-circle` | Circular elements        |

### Elevation

Use shadows sparingly to communicate visual hierarchy.

| Variable        | Purpose                       |
| --------------- | ----------------------------- |
| `--shadow-none` | Flat content                  |
| `--shadow-sm`   | Buttons and inputs            |
| `--shadow-md`   | Cards and code blocks         |
| `--shadow-lg`   | Dropdowns and floating panels |
| `--shadow-xl`   | Modals and dialogs            |

### Responsive breakpoints

Mylo follows a mobile-first approach.

| Breakpoint  | Minimum width |
| ----------- | ------------- |
| Small       | 40rem         |
| Medium      | 48rem         |
| Large       | 64rem         |
| Extra large | 80rem         |
| 2X large    | 96rem         |

### Content widths

| Variable        | Purpose                    |
| --------------- | -------------------------- |
| `--width-prose` | Educational articles       |
| `--width-sm`    | Forms                      |
| `--width-md`    | Documentation              |
| `--width-lg`    | Standard layouts           |
| `--width-xl`    | Homepage and dashboards    |
| `--width-2xl`   | Interactive visualizations |

## Animation

Animations should communicate changes, guide attention or
demonstrate educational concepts.

| Duration | Purpose                     |
| -------- | --------------------------- |
| 0ms      | Immediate changes           |
| 150ms    | Hover effects               |
| 250ms    | General transitions         |
| 400ms    | Panels and page transitions |
| 600ms    | Content introductions       |
| 1000ms   | Educational demonstrations  |

Use the predefined duration and easing variables.

Respect the user's reduced motion preferences through
`prefers-reduced-motion`.

Essential educational information must remain available
when animations are disabled.

## Mathematical highlighting

Mathematical colours represent the meaning of a variable.

Equivalent concepts should retain consistent colours across
equations, Python implementations and visualizations.

| Role       | Colour | Mathematical example | Python example |
| ---------- | ------ | -------------------- | -------------- |
| Input      | Teal   | x                    | `x`            |
| Weight     | Purple | w                    | `weight`       |
| Bias       | Orange | b                    | `bias`         |
| Prediction | Yellow | ŷ                    | `y_pred`       |
| Target     | Pink   | y                    | `y_true`       |
| Error      | Coral  | e                    | `error`        |

### Variable highlighting

Use the `data-math-role` attribute to associate elements
with their mathematical meaning.

```tsx
<span data-math-role="weight">w</span>
<span data-math-role="weight">weight</span>
```

### Equation presentation

Use the following CSS classes for mathematical content.

| Class               | Purpose                      |
| ------------------- | ---------------------------- |
| `.math-inline`      | Expressions within sentences |
| `.math-display`     | Standalone equations         |
| `.math-definitions` | Variable definitions         |

Long equations should support horizontal scrolling without
causing the entire page to overflow.

## Accessibility

All components should follow these conventions.

- Support keyboard navigation.
- Provide visible focus indicators.
- Maintain sufficient colour contrast in both themes.
- Respect reduced motion preferences.
- Use semantic HTML elements.
- Provide meaningful alternative text for informative images.
- Preserve readability when users increase text size.
- Ensure colour is never the sole means of conveying information.

Mathematical variables should include descriptive labels.
Graphs should use distinguishable markers or line styles.
Status messages should include descriptive text alongside colour.

## Motion and animation

Animations should reinforce Mylo's visual identity, communicate
interactivity and improve understanding of machine learning concepts.

### General principles

- Keep animations short, subtle and purposeful.
- Never delay access to website content.
- Avoid full-screen introductory animations.
- Avoid continuous decorative animations.
- Maintain consistent timing and easing.
- Preserve the usability of static content.

### Animation categories

| Category                    | Recommended duration |
| --------------------------- | -------------------- |
| Interactive feedback        | 100–200ms            |
| Hover effects               | 150–400ms            |
| Content entrances           | 300–500ms            |
| Melody formation            | 550ms                |
| Mathematical visualizations | 500–1500ms           |

### Easing conventions

- Use --ease-melody for Melody animations.
- Use --ease-entrance for content entrances.
- Use --ease-graph for mathematical visualizations.

### Performance

Prefer animating the following CSS properties:

- transform
- opacity

Avoid animating layout-dependent properties where possible:

- width
- height
- margin
- padding
- top
- left

Reserve sufficient space for animated elements before animations begin.

### Accessibility

- Respect the user's prefers-reduced-motion preference.
- Ensure content remains available without animation.
- Never require animation completion before interaction.
- Preserve keyboard navigation and visible focus indicators.
- Ensure essential information is understandable without motion.

### Educational animations

Animations should help communicate mathematical relationships,
model behaviour and changes in data.

Whenever practical, educational animations should support:

- Pausing
- Replaying
- Resetting
- Step-by-step progression

### Theme compatibility

Animations must support both light and dark themes and use the
existing design system colour variables.

### Initial and repeat visits

Homepage entrance animations should play once per browser tab
session when the homepage is the initial destination.

- Store animation completion using sessionStorage.
- Do not replay entrance animations during internal navigation.
- Do not replay entrance animations when switching themes.
- Do not replay entrance animations following a page refresh.
- Skip entrance animations when reduced motion is enabled.
- Preserve access to content when browser storage is unavailable.
- Keep optional hover animations independent of entrance animations.

Use the following storage key:

`mylo-intro-played`

Educational animations may be replayed independently through
explicit user interaction.
