# Decisions

Newest first. Each entry says what changed and why.

## 2026-12-27: Project skeleton

- **Backend and frontend are separate packages.** Each has its own lockfile and CI job.
- **Exact version pins.** Builds stay the same on every machine.
- **TypeScript 6.0, not 7.** typescript-eslint 8.77.0 supports versions below 6.1.
- **jsdom 29.1.1, not 31.** Versions 30 and later need Node 24.15 or newer.
- **Tests call the app through `httpx`.** FastAPI's test client now expects `httpx2`,
  and using `httpx` directly avoids another dependency.
- **`GET /health` does not check the database.** Nothing uses the database yet.
- **Interface text lives in `locales/`.** The Tamil and Hindi files need review by a
  native speaker.
- **Postgres container: not run.** Docker was not installed on the development machine.
