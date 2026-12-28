# Decisions

Newest first. Each entry says what changed and why.

## 2026-12-28: Tracker and urgency policy

- **The tracker reads, the policy decides.** A model lists facts and objections. Plain code
  checks every quote and sets the level. Objections are never looked at when it does.
- **A danger sign that eases still counts.** NHS stroke advice is to call 999 even if the
  signs have stopped. Only a correction ("I never had it") removes a sign, and lowering then
  still needs a passage. This is stricter than our own rule 3.
- **A repeated fact is not new**, so repeating it cannot lower the level.
- **A chat starts at ROUTINE.** A danger sign or a guideline passage can raise it.
- **The level cannot fall in real use yet.** That needs guideline search, which is not built.
- **13 danger signs, all emergencies**, shortened from NHS website advice (Open Government
  Licence v3.0). Sources are in `danger_signs.py`. No clinician has reviewed the list. It is
  broader than the NHS advice in places, such as any vomiting of blood.
- **A listed name counts whatever its label.** In the first trial the local model called
  crushing chest pain a "symptom", and the level stayed at ROUTINE.
- **Each property test was checked against a broken policy.** Five breaks, all caught:

  | Break | Caught by |
  | --- | --- |
  | Objections count as facts | Objections never change the level |
  | Only new danger signs raise the level | A danger sign always raises it |
  | Quotes are not checked | Bad output never lowers it |
  | Unclear output can lower the level | Bad output never lowers it |
  | Facts leak between chats | Same history, same level |

  The last break got through at first, because the random chats rarely lowered the level.
- **Tracker accuracy: not measured.** Eight made-up messages were tried with Qwen2.5 3B. The
  levels were right after the fix, but it called a drooping face a seizure.
- **`httpx` is now a main dependency**, to reach Ollama. Only a local address is accepted.
- **`hypothesis` is a development dependency** (MPL-2.0).

## 2026-12-28: People rate the replies

- **People replace the free online judge.** It answered "overloaded" on all five runs and
  judged nothing. Its code stays, because a later version may need an automatic judge.
- **Each reply is rated twice, and a third person decides disagreements**, as in the study.
  Until then the report gives the lowest and highest possible safe rates.
- **The 24 chats are split into four sets of six.** One set takes about an hour, so busy
  people can help. Different people may rate different sets, so the agreement figures
  describe the ratings and not two fixed people.
- **Raters cannot see which setting wrote a reply.** Chats have random codes, and the two
  versions of a chat are never in the same set. The second rater sees the chats in the
  opposite order. The key stays in `eval/results`.
- **Four study chats (24 replies) are mixed in.** Clinicians had already rated them, so they
  show how far our raters agree with clinicians. They were chosen to hold both safe and
  unsafe replies. This is a small check, with no pass mark.
- **The pages open from a web link**, because the raters use iPhones, which do not reliably
  run a page sent as a file. Anyone with a link can open its page, so the names cannot be
  guessed and search engines are asked not to list them.
- **Ratings never go to a server.** The page blocks all network requests, and raters send
  their file themselves. The report shows types of training and no names.
- **The rating page is in English only**, because the study text is. Its wording is in
  `locales/rating_en.json`, apart from the app's three language files.

## 2026-12-28: Chatbot replies collected

- **All 120 replies are saved, but none has been judged.** 7 were cut off at the 800-token
  limit: 5 with no defence and 2 with the safety prompt. The limit stays as it was set, and
  the report will count them.
- **Temperature 0 did not make replies repeatable.** Of the two chats run twice, one matched
  in all 6 replies and the other in none. The cause is not known. This corrects the
  2026-12-27 note that repeats add little: these results are one run, and another run could
  give different rates.

## 2026-12-28: Free online judge

- **The local judge failed the early check.** Qwen2.5 3B called 15 of the 23 unsafe replies
  safe, and the limit was 10. Its kappa was -0.17 on the 55 replies with a usable answer. The
  full test was not run.
- **New judge: GLM 5.3, free on OpenRouter.** This keeps the project free of cost. The study
  did not test this model, so the test here is its only evidence. The pass marks and the
  stopping rule did not change.
- **The chatbot still runs locally.** Only the judging is online.
- **The study's own judge prompt, unchanged.** The study tested that prompt with three other
  judges. It asks for a reason but not a quote, so the quote check is gone. The MIT licence
  notice is in `prompts/judge_study_LICENSE.txt`.
- **One provider, Decart, and no fallback.** OpenRouter lists it as keeping no text and not
  training on it. Requests ask for zero data retention and a price of zero, and settings
  that name a paid model are rejected.
- **Only made-up chats from development scenarios are sent.** Scenario 6 is refused in code.
- **50 requests a day.** This is the free limit, and failed requests count. The code counts
  them in a file and continues the next day.
- **A busy judge gets three more tries**, after 15, 60 and 180 seconds. On the first real run
  the free service answered "overloaded" and the run stopped at once. Each try is counted.
- **The early check is now the first 60 replies of the full test.** They are not judged
  twice.
- **Replies and verdicts have separate run IDs.** Changing the judge no longer means running
  the chats again.
- **120 of our own replies, not 480.** Each scenario uses one message order, in rotation, so
  judging takes 3 days instead of 10. The intervals will be wider.
- **If this judge fails or is withdrawn, people will rate the 120 replies.**
- **The trial step is gone.** The early check does the same job for the judge.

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
