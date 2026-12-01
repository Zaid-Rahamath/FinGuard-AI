```
CLAIMS TESTED: 118
EXACT-LABEL ACCURACY (supported / contradicted / not_found): 112/118 = 94.9%

CONFUSION MATRIX (rows = correct label, columns = what the system said)
                   supported  contradicted     not_found         error
supported                 42             0             0             0
contradicted               5            47             0             0
not_found                  1             0            23             0

CATCHING BAD CLAIMS (anything not 'supported' counts as flagged)
  recall    (bad claims caught):          70/76 = 92.1%
  precision (flagged claims truly bad):  70/70 = 100.0%
  false alarms (true claims flagged):    0/42 = 0.0%

BY KIND OF CLAIM
category               n  right label  flagged as bad
true_exact            30       100.0%            0.0%
true_paraphrase       12       100.0%            0.0%
wrong_number          31        96.8%           96.8%
wrong_direction       10        80.0%           80.0%
wrong_entity          11        81.8%           81.8%
invented              18       100.0%          100.0%
unsupported_cause      6        83.3%           83.3%
  (for true_* rows, 'flagged as bad' should be LOW; for all the others it should be HIGH)

CORRECTIONS (tried on 47 of 47 wrong claims that the system labeled contradicted)
  fix contains the right fact:               46/47 = 97.9%
  fix passed the re-check:                   47/47 = 100.0%
  passed re-check AND has the right fact:    46/47 = 97.9%
  passed re-check but WRONG fact (fooled it): 1
  model could not produce a fix:             0

MISTAKES (6)

  [wrong_number] correct: contradicted | system said: supported
    claim:    NVIDIA had $24.8 billion of marketable equity securities as of July 26, 2026.
    evidence: As of July 26, 2026, we had $56.6 billion in cash, cash equivalents, and marketable debt securities as well as $42.8 billion of marketable equity securities.
    reason:   Passage [4] explicitly states that NVIDIA had $42.8 billion of marketable equity securities as of July 26, 2026, which contradicts the claim of $24.8 billion.

  [wrong_direction] correct: contradicted | system said: supported
    claim:    NVIDIA's revenue from customers headquartered outside the United States decreased to 38% in the second quarter of fiscal year 2027 from 30% a year earlier.
    evidence: Revenue from sales to customers headquartered outside of the United States accounted for 38% and 30% of total revenue for the second quarter and first half of fiscal year 2027, respectively, and 30% and 35% of total revenue for the second quarter and first half of fiscal year 2026, respectively.
    reason:   The passage states that revenue from customers outside the US was 38% in Q2 FY2027 and 30% in Q2 FY2026, matching the claim's numbers and direction of change.

  [wrong_direction] correct: contradicted | system said: supported
    claim:    NVIDIA's Hyperscale revenue declined 13% sequentially.
    evidence: Hyperscale revenue more than doubled from a year ago and increased 13% sequentially on the strength of Blackwell Ultra.
    reason:   The passage explicitly states that hyperscale revenue increased 13% sequentially, matching the claim.

  [wrong_entity] correct: contradicted | system said: supported
    claim:    NVIDIA's ACIE revenue increased 13% sequentially.
    evidence: ACIE revenue increased 138% from a year ago and 25% sequentially driven by end-demand from AI natives, enterprises, and sovereign customers, as well as hyperscalers utilizing AI clouds.
    reason:   The passage explicitly states ACIE revenue increased 25% sequentially, which contradicts the claim of 13%.

  [wrong_entity] correct: contradicted | system said: supported
    claim:    NVIDIA's income tax expense was $4.8 billion for the second quarter of fiscal year 2027.
    evidence: Income tax expense was $11.8 billion and $4.8 billion for the second quarter, and $23.4 billion and $7.9 billion for the first half, of fiscal years 2027 and 2026, respectively.
    reason:   The passage explicitly states that NVIDIA's income tax expense for the second quarter of fiscal year 2027 was $4.8 billion, matching the claim exactly.

  [unsupported_cause] correct: not_found | system said: supported
    claim:    NVIDIA's operating lease costs increased because of new office buildings.
    evidence: Operating lease costs were $208 million and $109 million for the second quarter, and $379 million and $210 million for the first half, of fiscal years 2027 and 2026, respectively.
    reason:   The passage shows operating lease costs increased from $109 million in Q2 2026 to $208 million in Q2 2027, indicating an increase due to new office buildings.

FIXES THAT MISSED THE RIGHT FACT (1)

  claim:   NVIDIA recorded the $4.5 billion H20 charge in the second quarter of fiscal year 2026.
  needed:  ['first quarter']
  got:     NVIDIA recorded a $4.5 billion H20 charge in the first half of fiscal year 2026.
```
