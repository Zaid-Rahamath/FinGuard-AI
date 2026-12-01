```
CLAIMS TESTED: 118
EXACT-LABEL ACCURACY (supported / contradicted / not_found): 115/118 = 97.5%

CONFUSION MATRIX (rows = correct label, columns = what the system said)
                   supported  contradicted     not_found         error
supported                 42             0             0             0
contradicted               0            52             0             0
not_found                  0             3            21             0

CATCHING BAD CLAIMS (anything not 'supported' counts as flagged)
  recall    (bad claims caught):          76/76 = 100.0%
  precision (flagged claims truly bad):  76/76 = 100.0%
  false alarms (true claims flagged):    0/42 = 0.0%

BY KIND OF CLAIM
category               n  right label  flagged as bad
true_exact            30       100.0%            0.0%
true_paraphrase       12       100.0%            0.0%
wrong_number          31       100.0%          100.0%
wrong_direction       10       100.0%          100.0%
wrong_entity          11       100.0%          100.0%
invented              18        88.9%          100.0%
unsupported_cause      6        83.3%          100.0%
  (for true_* rows, 'flagged as bad' should be LOW; for all the others it should be HIGH)

CORRECTIONS (tried on 52 of 52 wrong claims that the system labeled contradicted)
  fix contains the right fact:               52/52 = 100.0%
  fix passed the re-check:                   52/52 = 100.0%
  passed re-check AND has the right fact:    52/52 = 100.0%
  passed re-check but WRONG fact (fooled it): 0
  model could not produce a fix:             0

MISTAKES (3)

  [invented] correct: not_found | system said: contradicted
    claim:    NVIDIA reached a one-time settlement with the Internal Revenue Service in the second quarter.
    evidence: We are currently under examination by the Internal Revenue Service for our fiscal years 2023 and 2024.
    reason:   The passages state NVIDIA is under IRS examination and cannot estimate settlement timing, contradicting the claim that a settlement was reached.

  [invented] correct: not_found | system said: contradicted
    claim:    NVIDIA issued $10.0 billion of new senior notes in the second quarter of fiscal year 2027.
    evidence: In June 2026, we issued an aggregate of $25.0 billion of senior unsecured notes across seven tranches for general corporate purposes.
    reason:   The passage states $25.0 billion was issued in June 2026 (Q2 FY2027), not $10.0 billion.

  [unsupported_cause] correct: not_found | system said: contradicted
    claim:    NVIDIA's income tax expense rose because of a one-time change in tax law.
    evidence: The effective tax rate increased primarily due to a lower percentage of tax benefits from stock-based compensation, foreign-derived deduction eligible income, and the U.S. federal research tax credit relative to the increase in income before income tax.
    reason:   The passages attribute the tax expense increase to lower tax benefits, not a one-time tax law change.
```
