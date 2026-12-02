# FaithfulMed error analysis

46 notes finished, 4 failed, 1155 atoms. Every number below is the Verifier's judgment unless it says hand-checked.

## 1. Errors at each stage

Targets: hallucination under 10% of outputs; faithfulness 85% or more; 80% of outputs at grade 8 or below. Refiner rows only include notes the Verifier sent back.

| Stage | Notes | Hallucination (notes) | Faithfulness | Omissions/note | Additions/note | Grade <= 8 |
|---|---|---|---|---|---|---|
| simplifier | 46 | 7% | 96% | 0.5 | 1.7 | 65% |
| readability | 46 | 17% | 94% | 0.8 | 2.9 | 83% |
| refiner_1 | 10 | 20% | 98% | 0.7 | 2.2 | 80% |
| refiner_2 | 2 | 50% | 98% | 1.0 | 1.5 | 50% |
| final | 46 | 2% | 95% | 0.7 | 2.9 | 83% |
| baseline | 46 | 13% | 95% | 0.5 | 1.4 | 30% |

## 2. Which content types produce errors

Rates are per 100 atoms of that type, so common types don't look worse just for being common. With fewer than about 20 atoms in a row, treat it as a hint.

| Type | Atoms | Hallucinations at draft | Hallucinations final | Distorted final | Unsupported final | Omitted final |
|---|---|---|---|---|---|---|
| diagnosis | 386 | 0 | 1 | 2 | 3 | 3 |
| symptom | 249 | 0 | 0 | 0 | 2 | 0 |
| lab_value | 183 | 0 | 0 | 0 | 1 | 3 |
| procedure | 139 | 1 | 0 | 0 | 1 | 4 |
| medication | 139 | 2 | 0 | 1 | 0 | 1 |
| instruction | 59 | 0 | 0 | 0 | 0 | 10 |

Claims tied to no fact (additions) in the final texts: 12 unsupported, 87 background. How claims were linked to facts: {'evidence': 3378, 'none': 583, 'words': 135}.

## 3. Errors by assertion status

Negated, uncertain, past and family facts are where meaning flips most easily.

| Assertion | Atoms | Hallucinations at draft | Hallucinations final | Distorted final | Unsupported final | Omitted final |
|---|---|---|---|---|---|---|
| present | 776 | 0 | 0 | 0 | 2 | 3 |
| absent | 218 | 0 | 0 | 0 | 1 | 2 |
| past | 107 | 4 | 0 | 0 | 0 | 4 |
| possible | 43 | 0 | 0 | 9 | 2 | 0 |
| family | 11 | 0 | 0 | 0 | 0 | 27 |

## 4. Where errors are born and whether they get fixed

An error here is one fact with one problem (distorted, unsupported or omitted). Born = the first checkpoint where the Verifier reports it.

| Born at | Gone by the end | Still in final text |
|---|---|---|
| simplifier | 36 | 14 |
| readability | 16 | 37 |
| refiner_1 | 0 | 2 |
| refiner_2 | 0 | 0 |

## 5. Does the Refiner help?

Counted per note, before and after each pass.

| Pass | Notes refined | Hallucination fixed | Hallucination introduced | Still hallucinating | Changes applied | Problems left unresolved |
|---|---|---|---|---|---|---|
| pass 1 | 10 | 6 | 0 | 2 | 29 | 4 |
| pass 2 | 2 | 1 | 0 | 1 | 1 | 2 |

## 6. What kind of distortions

From simple text checks, so read the examples in claims.csv before trusting them.

| Subtype | Count |
|---|---|
| other | 18 |
| timing | 5 |
| negation flipped | 3 |

## 7. Major hallucinations left in final texts (first 10)

| Note | Type | Label | Claim | Evidence |
|---|---|---|---|---|
| 3419 | diagnosis | distorted | You had kidney failure. | She also has renal insufficiency |
| 3419 | diagnosis | distorted | You had kidney failure. | 3. Renal insufficiency. |

## 8. Notes that failed

| Note | Error |
|---|---|
| 1750 | ExtractionValidationError: Extraction failed source validation after 2 attempt(s). 4 issue(s) from 2 check(s): family owner, quote. | cause: None |
| 3121 | ExtractionValidationError: Extraction failed source validation after 2 attempt(s). 3 issue(s) from 2 check(s): quote, text. | cause: None |
| 3220 | ExtractionValidationError: Extraction failed source validation after 2 attempt(s). 2 issue(s) from 2 check(s): quote, text. | cause: None |
| 3291 | ExtractionValidationError: Extraction failed source validation after 2 attempt(s). 7 issue(s) from 3 check(s): family owner, overlap, text. | cause: N |

## Hand check

| Question | Answer |
|---|---|
| Of the Verifier's hallucination flags, how many are real? | 0/0 (-) |
| Of the claims it called supported, how many are actually errors? | 0/0 (-) |

Delete hand_check.csv to draw a new sample after a new run.
