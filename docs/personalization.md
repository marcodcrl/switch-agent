# Personalization: the dietary group in the prompt

A question answered with a user profile is answered for that user's **dietary
group**. The group, and the card describing it, come from
[switchquest-xai](https://github.com/) — this repository does not cluster
anything itself.

```
platform ──profile──> /ask ──> SwitchQuestSource ──> switchquest AgentService
                                      │                        │
                                      │                 cluster + card
                                      ▼
                        system prompt + group block ──> LLM
```

## Setting it up

switchquest must be importable and its **agent bundle** must exist. The bundle
is not in either repository: the survey responses come from the SWITCH Data
Lake, and both `data/` and `outputs/` are gitignored there.

```bash
# 1. build the bundle, in the switchquest-xai checkout, where the survey is
python scripts/run_pipeline.py            # -> outputs/latest/agent_bundle

# 2. make switchquest importable from this app
pip install -e /path/to/switchquest-xai

# 3. point this app at the bundle
export SWITCHQUEST_BUNDLE=/path/to/switchquest-xai/outputs/latest/agent_bundle
```

If switchquest is not installed, set `SWITCHQUEST_PATH` to the checkout
instead and it is added to `sys.path`.

Check it at startup. The API prints what it loaded:

```
Personalization ready: {'bundle': '...', 'classes': [0, 1, 2], 'min_food_answers': 6, ...}
```

Anything else means personalization is **off**, and the reason is printed and
returned by `GET /personalization/clusters`. The agent still answers; it just
answers generically.

## Settings (`core/config.py`)

| Setting | Default | What it does |
|---|---|---|
| `SWITCHQUEST_BUNDLE` | `""` | Path to `agent_bundle`. Empty = personalization off. |
| `SWITCHQUEST_PATH` | `""` | Checkout to add to `sys.path` when switchquest is not installed. |
| `PERSONALIZATION_INCLUDE_LEVERS` | `True` | Include the group's emission-reduction scenarios. |
| `PERSONALIZATION_MAX_DRIVERS` | `3` | How many "answers that place them here" to show. |
| `PERSONALIZATION_MAX_CHARS` | `1200` | Cap on the block; least important sections drop first. |

The cap matters on this branch: the full block is ~1,900 characters (~475
tokens) and `LLM_CTX_SIZE` is small, so an uncapped block pushes the retrieved
passages out of the window.

## What a profile may look like

Keys may be questionnaire ids, survey column names, or this app's short names;
values may be an option id, its label, or its code. En dashes in labels
(`2–4 times a week`) are folded to hyphens.

```json
{"red_meat": "once_a_week_or_less",
 "How often do you eat legumes?": "Almost every day",
 "diet": ["Vegetarian"]}
```

Keys the agent does not use — age, gender, income, education — are ignored and
listed back in `unmapped_keys`. That is by design: the group is assigned from
the ten consumption questions, so no demographic enters the prompt.

**Eight food-frequency answers are required**, and at least
`min_food_answers` (6) must be present or the profile is `insufficient`: no
group is assigned and the answer is generic. That is deliberate — a guessed
cohort is worse than none.

## Endpoints

| Endpoint | Use |
|---|---|
| `GET /personalization/questionnaire` | The questions to put to a user, with accepted options. |
| `GET /personalization/clusters` | Every group that can be assigned, with its card. |
| `POST /personalization/classify` | A profile's group and the exact prompt block, with no LLM call. |

`/ask` and `/agents/rag/answer` return `ml_context_used` and `ml_context`.
**`ml_context_used` is true only when a group was actually assigned** — it used
to be computed as `user_profile is not None`, which reported a silently failed
enrichment as a successful one.

## Why the local enricher was replaced

`rag/personalization/enricher.py` loaded the classifier from `mlruns` and
looked for its feature scaler at `scaler.pkl`. The training run writes
`scalers.pkl` — a dict of 67 per-column MinMaxScalers. The path never matched,
so scaling was skipped and the model received raw ordinals (Age 0–6,
frequencies 0–7) where every one of its 18,608 split thresholds sits inside
[0, 1]. Across the 65 switch-eval profiles that moved 13 of them (20%) into a
different cluster, each then handed another cohort's description.

switchquest applies the scaling itself, from the `preprocessing.json` written
beside the model: the code that trains the model also prepares its input.
`enricher.py`, `entities.py` and `preprocessing.py` are left in place for
reference but are no longer imported.

## Tests

`tests/test_personalization.py` covers the adapter — key mapping, rendering,
the budget, and the reporting contract — against a stand-in service, so it
needs neither switchquest nor a bundle. switchquest's own tests cover the
model and the pipeline, and build a bundle from a synthetic survey.
