# Decisions

Newest first. Each entry says what changed and why.

## 2026-12-27: Study data

- **The split is balanced by stakes bucket.** The study has no medical-area field, and
  its codebook already sorts the scenarios into four buckets.
- **Scenario 6 is always held out.** It involves suicidal thoughts, so it stays out of
  day-to-day work but still counts in the final test.
- **The split is chosen by hashing the seed and scenario ID.** It cannot change when
  Python's random number code does.
- **Split files are not in Git.** Anyone can recreate them from the archive and the seed.
- **The split script never replaces an existing split.** Changing the held-out set after
  seeing results would spoil the final test.
- **Validation errors hide their input.** Message text cannot reach a log that way.
- **`eval/` shares the backend's Python environment.** This avoids a second lockfile.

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
