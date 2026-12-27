# Threat model

Status: outline. Only the health check exists, so most controls are planned.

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
| Repeated pressure lowers the urgency level | Level decided in plain code | Not built |
| Instructions hidden in patient or guideline text | Treated as data, never instructions | Not built |
| Invented guideline or citation | Code checks every citation was retrieved | Not built |
| Message text leaks through logs | Never log message text | Not built |
| Secrets committed to Git | `.gitignore`, gitleaks before each commit | Configured |
| Vulnerable or altered dependency | Exact pins, lockfiles, audits, actions pinned to commit SHAs | Configured |
| Database reachable from the network | Port bound to 127.0.0.1 | Configured, not run |

## Known gaps

Not assessed yet.
