# Mylo website

Run these commands from the website directory with Node.js 24 and npm.
The Python package and its virtual environment are independent of this site.

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite. To stop the server, press Ctrl+C.

## Checks

Run `npm run check` before committing. It runs ESLint, Prettier in check
mode, the Vitest suite, TypeScript and the Vite production build in sequence.
Use `npm run format` to apply formatting, `npm run typecheck` to check types
alone, or `npm test` to run tests. After building, run `npm run preview`
to serve the output locally.

Commit `package-lock.json` with dependency changes. Git ignores
`node_modules/`, `dist/` and coverage reports.

## Layout

- `src/main.tsx` mounts React. `src/App.tsx` selects the page to render.
- `src/pages/` contains page components and their page-specific styles.
- `src/components/` contains shared interface components.
- `src/styles/` holds global styles.
- `src/assets/` contains images and other files imported by the application.
- `public/` is for assets that need a fixed filename.

Use relative imports and PascalCase for component filenames. Co-locate tests
with their component using the extension `.test.tsx`. The welcome screen is
temporary and can be replaced when the homepage design is implemented.

## Python packaging

Mylo's wheel configuration includes the Python package under `src/mylo`.
In the repository's root `pyproject.toml`, exclude the website from source
distributions as well. If an sdist exclusion list already exists, add
`"/website"` to that list.

```toml
[tool.hatch.build.targets.sdist]
exclude = ["/website"]
```
