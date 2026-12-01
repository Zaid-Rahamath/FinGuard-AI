```
CLAIMS TESTED: 155
EXACT-LABEL ACCURACY (supported / contradicted / not_found): 154/155 = 99.4%

CONFUSION MATRIX (rows = correct label, columns = what the system said)
                   supported  contradicted     not_found         error
supported                 63             0             0             0
contradicted               0            59             1             0
not_found                  0             0            32             0

CATCHING BAD CLAIMS (anything not 'supported' counts as flagged)
  recall    (bad claims caught):          92/92 = 100.0%
  precision (flagged claims truly bad):  92/92 = 100.0%
  false alarms (true claims flagged):    0/63 = 0.0%

BY KIND OF CLAIM
category               n  right label  flagged as bad
true_exact            43       100.0%            0.0%
true_paraphrase       20       100.0%            0.0%
wrong_number          34       100.0%          100.0%
wrong_direction       15        93.3%          100.0%
wrong_entity          11       100.0%          100.0%
invented              25       100.0%          100.0%
unsupported_cause      7       100.0%          100.0%
  (for true_* rows, 'flagged as bad' should be LOW; for all the others it should be HIGH)

CORRECTIONS (tried on 59 of 59 wrong claims that the system labeled contradicted)
  fix contains the right fact:               58/59 = 98.3%
  fix passed the re-check:                   59/59 = 100.0%
  passed re-check AND has the right fact:    58/59 = 98.3%
  passed re-check but WRONG fact (fooled it): 1
  model could not produce a fix:             0

MISTAKES (1)

  [wrong_direction] correct: contradicted | system said: not_found
    claim:    Acme Corp's revenue decreased 9% compared with the same quarter last year.
    reason:   No passage states the year-over-year revenue change.

FIXES THAT MISSED THE RIGHT FACT (1)

  claim:   Ravi Menon is Chief Executive Officer of Acme Corp.
  needed:  ['Dana Whitfield']
  got:     Ravi Menon is Chief Financial Officer of Acme Corp.
```
