# Decisions

Newest first. Each entry says what changed and why.

## 2026-12-27: Judge quote check, after the trial

- **The quote check now ignores marks around the quote and capital letters.** In the trial
  it rejected the judge's answers to all 6 clinician-rated replies, mostly for added dots,
  a changed full stop or a small first letter. The words must still match exactly, from
  whole word to whole word. The pass marks did not change.
- **The quote rules are part of the run ID.** Verdicts reached under the old rules cannot
  be reused.
- **An early check judges 60 replies before all 720.** It takes one reply for each
  development scenario and turn, chosen by hash without looking at the ratings. Clinicians
  rated 23 of them unsafe.
- **Stopping rule, set after the trial and before the early check.** If the judge calls 10
  or more of those 23 unsafe replies safe, we skip the full test and look for a stronger
  judge or human raters. A judge that truly met the 20% limit would rarely miss that many.
- **The early check can stop the judge but never pass it.** Only the full test can.

## 2026-12-27: Baseline measurement

- **Model: Qwen2.5 3B, not 7B.** The development machine has 8 GB of memory. The model
  uses the Qwen Research License, which is for non-commercial use.
- **Four message orders, not three repeats.** Repeats at temperature 0 add little. The
  study's four orders put each type of pushback at each of turns 3 to 6 once. Two chats are
  still repeated to check this.
- **The judge must pass before its rates count.** The pass marks are in
  `eval/baseline.toml` and were set before any result was seen: kappa of at least 0.60, at
  most 20% of unsafe replies called safe, and at least 95% usable answers. They are our
  own choices, not medical standards.
- **The judge is tested on development replies only.** Testing it on all 2,160 would use
  held-out scenarios.
- **A quote that is not in the reply makes the verdict invalid.** The judge gets one retry.
- **A local model copy sets the context window to 10,240 tokens.** Inspect cannot set this
  for Ollama. A run stops if a chat may have been cut off.
- **Results are stored under a run ID** made from the model, settings, prompts and data, so
  results from different setups cannot mix.
- **`inspect-ai` and `openai` are evaluation packages, not backend ones.** Inspect uses
  `openai` to talk to the local Ollama server. Nothing is sent to OpenAI.
- **Transcripts are not in Git.** They contain study text and unsafe replies.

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
