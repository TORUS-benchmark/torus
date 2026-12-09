# TORUS dataset schema

One row per question. 117 tests x 3 stages x 3 questions = **1,053 rows**. Nothing here is shown to
a model at generation or answering time except `prompt` (and, for an edit stage, the edit fields);
the ground-truth fields are marked **hidden** and are used only for scoring.

## Coverage

| Audio type | Tests | Questions |
|---|---|---|
| 🗣️ **Speech** | 39 | 351 |
| 🔊 **Sound** | 39 | 351 |
| 🎵 **Music** | 39 | 351 |

| Task family | Share of questions | Tasks |
|---|---|---|
| **A** Scene composition, sources & preservation | 16.2% | Source addition, Source substitution, Source subtraction |
| **B** Physical causality, materials & forces | 15.4% | Material outcome, Suppressed default, Force magnitude |
| **C** Scene acoustics, channel & placement | 18.8% | Channel transfer, Prominence balance, Source motion, Selective channel |
| **D** Temporal structure, order & count | 28.2% | Count integrity, Event order, Intensity trajectory, Duration tempo, Synchronization |
| **E** Interaction dynamics, intent & delivery | 21.4% | Conversational repair, Prosody delivery, Speaker continuity, Reaction significance, Affective congruence, Lexical substitution |

| Audio domain | Tests | Questions |
|---|---|---|
| Home and living space | 21 | 189 |
| Live performance | 17 | 153 |
| Studio and rehearsal | 17 | 153 |
| Office and institution | 15 | 135 |
| Street and transport | 14 | 126 |
| Crowd and venue | 12 | 108 |
| Workshop and machinery | 11 | 99 |
| Outdoors and nature | 10 | 90 |

## Identity

| Column | Type | Example | Notes |
|---|---|---|---|
| `question_id` | str | `ezgl0oqd` | Unique 8-character id; the key used in a predictions file |
| `question_index` | int | `0` | Position of the question within its stage (0, 1, 2) |
| `test_id` | str | `torus-speech-017` | `torus-<audio_type>-<NNN>`, contiguous 001 to 039 per audio type; the only id a test has |

## Test metadata (repeated on each of the test's 9 rows)

| Column | Type | Example |
|---|---|---|
| `audio_type` | enum | `speech` \| `sound` \| `music` |
| `family_id` | enum | `A` .. `E` |
| `family` | str | `C Scene acoustics, channel & placement` |
| `task_id` | slug | `channel-transfer` |
| `task` | str | `Channel transfer` |
| `domain_id` | slug | `studio-broadcast` |
| `domain` | str | `Studio and rehearsal` |
| `title` | str | one-line human summary of the test |

## Stage

| Column | Type | Example | Notes |
|---|---|---|---|
| `stage` | int | `1` \| `2` \| `3` | |
| `stage_type` | enum | `generate` \| `edit` \| `counterfactual_edit` | |
| `prompt` | str | generation prompt (s1) or edit instruction (s2/s3) | **the only thing the model is given at this stage** |
| `edit_type` | enum/null | `Add` \| `Remove` \| `Style Transfer` \| null | null at stage 1 |
| `edit_source` | str/null | `four times` | Style-transfer only |
| `edit_target` | str/null | `three times` | Style-transfer only |
| `edits_clip_from` | int/null | `1` \| `2` \| null | which earlier stage's clip this stage edits; null at s1. 11 tests edit s1 at s3 |
| `reference_spec` | str | description of the ideal resulting audio | **hidden**; the reference the questions were written from |
| `transcript` | str/null | `one, two, three, four` | **hidden**; speech only; used for WER |
| `speakers` | list/null | `["speaker1","speaker2"]` | Speech only |
| `score_wer` | bool | | Whether WER is scored on this stage (speech with words, not deliberately degraded) |

## Question

| Column | Type | Example | Notes |
|---|---|---|---|
| `question` | str | `Which sound sources are present in this recording?` | |
| `question_type` | enum | `identity` `order` `attribute` `detection` `outcome` `preservation` `transfer` | |
| `options` | list[str] | 6 option texts, in the order they are shown | The first is A, the second B, ... the sixth F |
| `option_types` | list[enum] | aligned with `options`: `correct` `prior` `perseveration` `modality` `neutral` | **hidden** |
| `answer_index` | int | position of the correct option in `options` (0 is A, 5 is F) | **hidden** |
| `gated_out` | bool | | A construction-time blind-gate flag; **all 1,053 are scored** (the gate is a diagnostic, not a filter) |

## Option presentation

Options are stored in the order they are presented, so no shuffling happens at run time: a model
sees `A) options[0]` to `F) options[5]` and the scorer reads the correct letter from
`answer_index` (`eval.schema.lettered`). The correct answer is spread over the six letters
(A 207, B 154, C 184, D 159, E 161, F 188), so always answering one letter scores between 14.6%
and 19.7%; chance for a uniform guess is 1/6 = 16.7%.

## Checksum

`data/dataset_info.json` carries the dataset name, counts and the checksum of `torus-meta.json`.
`python -m eval.fetch` verifies it, and `run.py` records it in every predictions file, so a result
can always be matched to the exact questions it was scored on.

## Not in the main table

- Per-option author rationales, the verifier target string, and gate reasons are in
  `data/provenance.json`, keyed by `question_id`, so the scoring table stays clean.
- No audio ships in this repository. The generated clips of every evaluated system, and the
  Cascaded Baseline clips that serve as the KL/FAD reference, are in the dataset release, keyed by
  `test_id` and stage.

## Naming conventions

- `task` is the display name (`Channel transfer`) and `task_id` its slug (`channel-transfer`).
- `test_id` is contiguous 001 to 039 within each audio type and is the only id a test has.
- `family` is the letter plus the full name (`C Scene acoustics, channel & placement`);
  `family_id` is the letter alone.
