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

switchquest-xai is a **git submodule** at `switchquest-xai/`, pinned to the
revision this app was built against. There is nothing to install and no
version to keep in step by hand.

```bash
git clone --recurse-submodules git@github.com:marcodcrl/switch-agent.git
git submodule update --init            # on a clone made without the flag
```

The defaults in `core/config.py` point into the submodule, so a checked-out
submodule needs no environment variables at all.

### The one manual step: the classifier

The submodule carries the whole agent bundle **except `rf_model.pkl`**:
switchquest-xai's `.gitignore` excludes `*.pkl`, so the model is not in the
repository. Copy it in from a pipeline run:

```bash
cp /path/to/a/run/rf_model.pkl switchquest-xai/outputs/latest/agent_bundle/
```

or, better, track it there once (it is ~1.7 MB) so a clone is self-sufficient:

```bash
cd switchquest-xai
git add -f outputs/latest/agent_bundle/rf_model.pkl && git commit
```

Until then the API starts and says exactly this, and answers without a group.

### Pointing elsewhere

`SWITCHQUEST_BUNDLE` overrides the bundle path — use it for a bundle built
outside the submodule. `SWITCHQUEST_PATH` overrides where switchquest itself
is imported from; an installed copy wins over both.

### Updating the pinned revision

```bash
git -C switchquest-xai pull origin for_platform
git add switchquest-xai && git commit -m "Bump switchquest-xai"
```

Re-run the pipeline afterwards: a bundle and the code that reads it belong to
the same revision.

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
| `SWITCHQUEST_DIR` | `<repo>/switchquest-xai` | The submodule. |
| `SWITCHQUEST_BUNDLE` | `<submodule>/outputs/latest/agent_bundle` | Path to `agent_bundle`. |
| `SWITCHQUEST_PATH` | `<submodule>` | Added to `sys.path` so no install is needed. |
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

## When it will not start

The loader checks the submodule and the bundle before anything else, so the
message names the cause:

| Message | Fix |
|---|---|
| `... run \`git submodule update --init\`` | The submodule is not checked out. |
| `Incomplete agent bundle ... missing rf_model.pkl` | See "the one manual step" above. |
| `No agent bundle at ...` | Build it, or set `SWITCHQUEST_BUNDLE`. |

## Tests

`tests/test_personalization.py` covers the adapter — key mapping, rendering,
the budget, and the reporting contract — against a stand-in service, so it
needs neither switchquest nor a bundle. switchquest's own tests cover the
model and the pipeline, and build a bundle from a synthetic survey.
