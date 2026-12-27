# Data

| Folder | Contents | In Git |
| --- | --- | --- |
| `raw/` | Original downloads. Read-only. | No |
| `dev/` | Development scenarios, written by `eval/split_scenarios.py`. | No |
| `heldout/` | Held-out scenarios, written by the same script. Used once, for the final test. | No |

Never put real patient data in any of these folders. Record the source URL,
licence and version of every dataset in `docs/DATA_CARD.md`.
