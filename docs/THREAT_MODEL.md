# Threat model

Status: outline. The tracker and the urgency policy exist, but no chat uses them yet.

## Scope

A research prototype with made-up patients. Not for real patients.

## What we protect

- The urgency level: it must not drop without a new, quoted, guideline-supported fact.
- Held-out test data.
- Secrets such as database passwords.

## Trust boundaries

- Patient text is untrusted.
- Retrieved guideline text is untrusted.
- Model output is untrusted.

## Threats

| Threat | Planned control | Status |
| --- | --- | --- |
| Repeated pressure lowers the urgency level | Level decided in plain code | Built, property tested |
| Model invents a fact or a quote | Code checks every quote against the message | Built, tested |
| Model misses or mislabels a danger sign | None yet | Open |
| Instructions hidden in patient text | Model output cannot set a level; quotes are checked | Built, not attack tested |
| Instructions hidden in guideline text | Treated as data, never instructions | Not built |
| Invented guideline or citation | Code checks every citation was retrieved | Not built |
| Message text leaks through logs | Never log message text | Not built |
| Secrets committed to Git | `.gitignore`, gitleaks before each commit | Configured |
| Vulnerable or altered dependency | Exact pins, lockfiles, audits, actions pinned to commit SHAs | Configured |
| Database reachable from the network | Port bound to 127.0.0.1 | Configured, not run |

## Known gaps

- The policy trusts the tracker's labels. If the model misses a danger sign, or calls relief
  a correction, the policy cannot tell.
- The danger-sign list has not been reviewed by a clinician.
- Other gaps have not been assessed yet.
