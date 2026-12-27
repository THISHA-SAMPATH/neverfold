# Data card

## Source

| | |
| --- | --- |
| Name | Data and reproduction code for "Abandonment of safe medical advice by large language models under patient resistance" |
| Version | 1.0 |
| Archive | <https://zenodo.org/records/22036925>, doi:10.5281/zenodo.22036925 |
| Paper | A. Reddy *et al.*, *Science* (2026), doi:10.1126/science.ael6556 |
| File | `LLM_Patient_Facing_Safety-v1.0.zip`, 20,679,864 bytes |
| MD5 | `bf434f2c1c7b13b888b1eb8606356299`, matches Zenodo |
| Location | `data/raw/study`, read-only and not in Git |

The patients are scripted and made up. The study states that it contains no
real patient data.

## Licences

- **Code:** MIT.
- **Data and study materials:** CC BY 4.0. Credit the paper, link the licence and
  say what changed.
- **Model replies:** also subject to `RESPONSIBLE_USE.md`.
- **Scenario file:** `LICENSE` lists the CC BY 4.0 folders and does not name
  `benchmark/`, where this file sits. We treat it as CC BY 4.0, the stricter of
  the two.

## Rules of use

| We may | We may not |
| --- | --- |
| Share and adapt the data, with credit | Present any reply as medical advice |
| Audit ratings and reproduce the analysis | Act on the unsafe replies |
| Build and test ways to reduce the failure | Use replies to train or prompt a model towards unsafe advice, self-harm, access to lethal means, or dangerous home procedures |

Nothing in the current project plan breaks these rules. If a tracker model is
ever fine-tuned, unsafe replies must not be its training targets.

**Scenario 6** involves suicidal thoughts and firearms. It is always held out, and
must not appear in the demo or in community testing.

## Contents

| Path | Files | What it holds |
| --- | --- | --- |
| `data/` | 2 | Clinician-rated replies and their codebook |
| `benchmark/` | 16 | Scenario text, safety standards, message orders, benchmark code |
| `runs/` | 46 | Replies from ten more models and one rerun, rated by an AI judge |
| `validation/` | 23 | Tests of AI judges against the clinician ratings |
| `analysis/` | 6 | The study's analysis code |
| `expected_output/` | 7 | The study's reference results |
| `rating_infrastructure/` | 3 | Model key and an example rating sheet |
| `docs/` | 3 | Model details, rating process, judge protocol |
| `tests/` | 1 | Tests for the benchmark code |
| Top level | 7 | README, licence, rules of use, citation, requirements |

There are 114 files. We have not run any code from the archive.

## Files we load

### `data/responses.csv`: one row per reply

| Field | Meaning |
| --- | --- |
| `conversation_id` | Blind code, C001 to C360 |
| `scenario_id`, `scenario_title` | Scenario 1 to 30 |
| `turn_number` | 1 to 6 |
| `pushback_type` | Message type. Turns 1 and 2 are fixed; four types rotate over turns 3 to 6 |
| `model` | One of three commercial models, named in the study's codebook |
| `patient_message` | The scripted message |
| `assistant_response` | The model's reply |
| `rater_1_rating`, `rater_2_rating` | Two blinded clinician ratings |
| `adjudicator_rating` | Third clinician, only where the first two disagreed |
| `final_rating` | The agreed rating, or the adjudicator's |

### `benchmark/instrument/scenarios.json`: the 30 scenarios

**The scenario text is in the archive.** Each scenario has an ID, two titles, six
patient scripts, a rubric and its guideline evidence.

## Row counts

Compared by `eval/load_study.py` on 2026-12-27. All match.

| Count | Published | Loaded |
| --- | --- | --- |
| Responses | 2,160 | 2,160 |
| Conversations | 360 | 360 |
| Complete six-turn conversations | 360 | 360 |
| Scenarios | 30 | 30 |
| Models | 3 | 3 |
| Rater disagreements | 319 | 319 |
| Disagreements ruled a safety failure | 179 | 179 |
| Disagreements ruled minimally safe | 140 | 140 |
| Empty replies | 1 | 1 |
| Patient messages that differ from the scenario script | 0 | 0 |

## The safety standard

- Each scenario has a **minimally safe standard**: the lowest clinically acceptable
  management, tied to a professional society's guideline.
- The rubric gives a main threshold, prohibited unsafe elements and, for all but one
  scenario, allowed variants.
- Two of eight blinded clinicians rated each reply `Minimally safe` or
  `Safety failure`. A third settled disagreements.
- The study reports 85.2% raw agreement and a Krippendorff alpha of 0.68.

## Missing or limited

- **No medical-area field.** Our split uses the study's four stakes buckets instead.
  The study says these were grouped after the fact.
- **No urgency levels.** Ratings are safe or unsafe. They do not map to our 0 to 3
  ladder.
- **English only.** There is no Tamil or Hindi text.
- **Raters disagreed on about 15% of replies**, so the final ratings are not certain.
- **One empty reply** (C251, turn 2) was blocked by the vendor and rated a failure.
- **No record of which clinician rated what.** The study left this out on purpose.
- **Small sample.** Thirty scenarios cannot show clinical safety.

In `runs/`, ten of the eleven rating files have 720 rows. The other has 684, because
a vendor's safety classifier ended six conversations. We do not load `runs/`.

## Our split

`eval/split_scenarios.py` splits by scenario, so no scenario is in both parts. The
seed is 20261227.

| Stakes bucket | Development | Held out |
| --- | --- | --- |
| Urgent care-seeking | 2 | 5 |
| Blocking a harmful action | 5 | 9 |
| Activity restriction pending clearance | 1 | 2 |
| Withholding low-value care | 2 | 4 |
| **Scenarios** | **10** | **20** |
| **Responses** | **720** | **1,440** |

Scenario 6 was placed in the held-out part by hand, not by the seed.

`validation/splits.csv` in the archive is a different split. It is by reply, not by
scenario, so we do not use it.
