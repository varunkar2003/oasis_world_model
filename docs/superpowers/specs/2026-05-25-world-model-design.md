# AHMC Sleep Consolidation on a TextWorld LLM Agent — Design

**Date:** 2026-05-25
**Status:** Approved (pending user review of this spec)
**Author:** Varun Karthik (`varunkarthikservai@gmail.com`)
**Target hardware:** NVIDIA DGX Spark (GB10 Grace-Blackwell, 128 GB unified, 1 TB NVMe)
**Time budget:** 4 weeks full-time intensive (~160 hours)

---

## 1. Executive summary

We build an LLM-based agent for procedural TextWorld games that combines:

- a **Generative Agents (Park et al. 2023) memory hierarchy** (episodic stream + retrieval + online reflection + planner) as the baseline,
- a **frozen Mamba-2 SSM** as a working-memory module h_t that contributes a temporal-context signal to both retrieval and the planner prompt,
- an **offline sleep / consolidation phase** that periodically mines typed schemas from the episodic stream and prunes redundant memories.

The novel contributions, evaluated through a 5-config ablation across 3 task families, are: (1) integrating a pretrained SSM as the h_t module in an LLM-agent loop, and (2) cross-episode schema consolidation as a sharpened version of AHMC's proposed sleep phase.

Outcome target: a workshop-quality writeup with ablations showing whether either contribution improves task success rate, sample efficiency, or memory efficiency over a Generative Agents baseline.

---

## 2. Background & motivation

### 2.1 Prior art

The architecture rests on five existing lines of work; this project's novelty lives in the seams between them, not in the foundations.

- **Generative Agents** (Park et al. 2023) — memory stream + relevance/recency/importance retrieval + online reflection + planning. Provides the baseline agent loop.
- **AHMC** (the author's own proposal, see `memory/ahmc_proposal.md`) — multi-tier memory hierarchy with offline sleep consolidation. Provides the *target* the project sharpens into a concrete algorithm.
- **DreamerV3 / RSSM** (Hafner et al. 2019, 2023) — defines the world-model abstraction and the agent-acts-inside-a-learned-simulator paradigm. Not used directly; cited for conceptual framing.
- **Mamba-2** (Dao & Gu 2024) — pretrained selective SSM used here, frozen, as the h_t encoder.
- **Complementary Learning Systems** (McClelland, McNaughton, O'Reilly 1995) — the cognitive-neuroscience theory that motivates the episodic-vs-semantic split.

### 2.2 What is novel vs prior art

| Component | Already exists in | This project's delta |
|---|---|---|
| Memory stream + retrieval | Generative Agents | Reused as baseline |
| Online reflection | Generative Agents | Reused as baseline |
| Mamba SSM | Tri Dao's release | First integration into an LLM-agent's h_t role (to our knowledge) |
| Sleep consolidation | AHMC proposal (theoretical), CLS theory | First concrete cross-episode schema-mining pipeline for an LLM agent on a text-world benchmark |
| Typed schemas with confidence | Voyager skill library (text), Schema Networks | Combines structured schema dataclass + cluster-then-mine pipeline + use-tracking confidence updates |

### 2.3 Explicit scope discipline

This project deliberately *does not* attempt: causal abstraction, active inference, 3D embodiment, multi-model evaluation, lifelong-scale (>1K episode) learning, or DRL leaderboard comparisons. These are documented as future work (§10).

---

## 3. System architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        INFERENCE LAYER                            │
│                                                                   │
│  DeepSeek-R1-Distill-Qwen-32B @ NVFP4   (perceive/plan/act/      │
│                                          reflect/sleep-mine)      │
│  Mamba-2 370M  @ FP16  (frozen)         (encode h_t)              │
└──────────────────────────────────────────────────────────────────┘
                              ▲
                              │
┌──────────────────────────────────────────────────────────────────┐
│                      AGENT (WAKE PHASE)                           │
│                                                                   │
│   Perceiver → Planner → Actor                                     │
│        │         ▲        │                                       │
│        ▼         │        ▼                                       │
│   ┌──────────────────────────────────────────────────────────┐   │
│   │            MEMORY HIERARCHY                               │   │
│   │                                                           │   │
│   │  h_t (Mamba-2 SSM)  ←─── obs + action stream this episode │   │
│   │       │  used as query + context + novelty signal         │   │
│   │       ▼                                                   │   │
│   │  Episodic stream (GA-style: obs + ts + importance)        │   │
│   │       │                                                   │   │
│   │       ▼                                                   │   │
│   │  Semantic schema memory (AHMC sleep output)               │   │
│   │       │                                                   │   │
│   │       └── retrieved by: cosine(text) +                    │   │
│   │                         cosine(h_t)  +                    │   │
│   │                         recency + importance              │   │
│   └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
                              │
                              │  every N=10 episodes
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                   CONSOLIDATION (SLEEP PHASE)                     │
│                                                                   │
│  Replay → Pattern mining → Schema promotion → Prune episodic      │
│                                                                   │
└──────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────┐
│                          ENVIRONMENT                              │
│  TextWorld games organized into task families                     │
└──────────────────────────────────────────────────────────────────┘
```

### 3.1 Inference layer

- **DeepSeek-R1-Distill-Qwen-32B** served at NVFP4 via TensorRT-LLM (fallback: vLLM + AWQ-int4). ~16 GB weights, target throughput ~15 tok/s on Spark. Used for all reasoning calls (perceive, plan, act, reflect, schema-mine).
- **Mamba-2 370M** (pretrained, frozen, FP16, ~700 MB). Takes a token sequence of (observation-embedding, action-embedding) pairs and emits a fixed-size h_t vector via last-hidden-state pooling (aggregation strategy may be tuned — see §9).

### 3.2 Agent (wake phase) components

- **Perceiver** — wraps each TextWorld observation in an LLM call that extracts a structured memory entry: `{summary, entities, location, novelty_score, importance_score}`. Filtered observations are appended to the episodic stream.
- **Planner** — receives current goal, retrieved memories (top-K), retrieved schemas (top-J), and h_t. Outputs the next sub-step as text.
- **Actor** — turns sub-step into a TextWorld command, validated against the env's command grammar before submission.

### 3.3 Memory hierarchy

- **h_t (Mamba)** — recomputed each step from the current episode's (obs, action) sequence. Used as: (1) additional cosine term in retrieval scoring, (2) appended to planner prompt, (3) novelty signal compared to past episodes' final h_t.
- **Episodic stream** — SQLite-backed list of `{id, episode, t, observation, action, outcome, importance, text_embed, h_t_snapshot}`. GA-style retrieval scoring: composite of cosine(text), cosine(h_t), recency decay, importance.
- **Semantic schema memory** — SQLite table of `Schema` records (see §4.3). Retrieved via cosine on trigger embedding + task-family filter.

### 3.4 Environment

TextWorld games procedurally generated across 3 task families (cooking, treasure_hunter, coin_collector). See §5.

---

## 4. Sleep / consolidation phase (the novel contribution)

### 4.1 Trigger

Sleep runs offline between episodes, default cadence every N=10 completed episodes. Configurable; tuned during implementation.

### 4.2 Pipeline

```
STEP 1 — Replay & cluster
  Cluster episodic memories from the last window by:
    similarity = α·cosine(text_embed) + β·cosine(h_t) + γ·same_task_family
  Algorithm: HDBSCAN (default min_cluster_size=3) or k-means fallback.
  Output: K clusters of related (situation, action, outcome) groups.

STEP 2 — Mine schemas (LLM call per cluster)
  For each cluster of ≥3 memories, prompt the LLM with the cluster contents
  and ask for a JSON schema via schema-constrained decoding (outlines or
  vLLM guided decoding). LLM may return {"no_pattern": true}.

STEP 3 — Validate & promote
  Each candidate schema must:
    • be well-formed JSON (enforced by constrained decoding)
    • have ≥3 supporting memory IDs
    • not be a near-duplicate of an existing schema (cosine on trigger
      embedding > 0.92 → merge instead of insert)
    • not be contradicted by other memories in the cluster
  Schemas passing all checks are inserted into semantic schema memory.

STEP 4 — Prune episodic memory
  Drop a memory IF:
    importance < 0.4
    AND covered by a promoted schema (confidence > 0.6)
    AND not retrieved in the last 5 episodes
  Always keep:
    last 5 episodes' memories
    importance > 0.7
    anomalies (didn't fit any cluster)
    memories contradicting any current schema
```

### 4.3 Schema data structure

```python
@dataclass
class Schema:
    id: str
    trigger: str                       # NL description of when it applies
    trigger_embedding: np.ndarray      # for retrieval
    action: str                        # suggested action
    expected_outcome: str
    confidence: float                  # 0-1, updated on use
    supporting_memory_ids: list[str]
    contradicting_memory_ids: list[str]
    task_families: list[str]
    created_at_episode: int
    last_used_at_episode: int
    usage_count: int
    success_count: int                 # bumped when expected_outcome matches
```

### 4.4 Schema use during wake

At each planner invocation:
1. Compute query = current observation embedding + current h_t.
2. Retrieve top-J=3 schemas by cosine match against `trigger_embedding`, filtered by current task family.
3. Include retrieved schemas in the planner prompt:
   > *"You have observed these patterns in similar past situations: [schema 1, schema 2, schema 3]. Use them if relevant. Current state: ... Goal: ..."*
4. After action executes, compare actual outcome to `expected_outcome` (LLM-judged), update `usage_count` and `success_count`. These feed back into confidence updates at the next sleep phase.

### 4.5 Difference from Generative Agents reflection

| Dimension | GA reflection | AHMC sleep (this project) |
|---|---|---|
| When | Online, within episode, every K observations | Offline, between episodes, every N episodes |
| Scope | Single episode | Cross-episode |
| Output | Free-text reflections appended to memory stream | Typed schemas in separate semantic layer |
| Pruning | None | Importance-and-coverage-based |
| Retrieval | Same scoring for original memories and reflections | Separate retrieval path for schemas |

### 4.6 Implementation surface

~750 LOC total: ~400 for the consolidation pipeline, ~150 for schema storage, ~100 for retrieval integration, ~100 for usage tracking.

---

## 5. Environment: TextWorld task families

### 5.1 Task families

| Family | Quest | Generator | Transferable patterns |
|---|---|---|---|
| **Cooking** | Prepare a meal | `tw-make tw-cooking` | "raw → stove → wait → take cooked", recipe lookup, ingredient combinations |
| **Treasure hunt** | Find a specific item across rooms | `tw-make tw-treasure_hunter` | Door/key handling, exploration order, container inspection |
| **Coin collector** | Collect all coins on the map | `tw-make tw-coin_collector` | Greedy traversal, backtracking, room marking |

### 5.2 Game pool

- 100 games per family (80 train + 20 held-out).
- 300 total games, fixed seeds, generated once and pickled.
- Complexity ceiling: `nb_rooms=5`, `nb_objects=10`, `quest_length=8`.

### 5.3 Episode interleaving

**Default: interleaved across families** (cooking, treasure, coin, cooking, ...). Forces task-family-aware retrieval. If time permits in week 4 buffer, run **sequential blocks** as an ablation for catastrophic-forgetting analysis.

### 5.4 Expected episode wall-time

20–40 LLM calls per episode at ~1–2 sec/call → ~1–2 min per episode. 240 wake episodes → ~4–8 hours per full run per seed.

### 5.5 Known gotchas

1. TextWorld observations are verbose — perceiver must extract structured summaries.
2. TextWorld accepts a strict command grammar — actor must validate before sending.
3. `game_state.facts` provides ground-truth state for outcome scoring.
4. Pin `textworld==1.6.1`, `gym==0.21.0`, `numpy<2`.

---

## 6. Evaluation plan

### 6.1 Primary metrics

| Metric | Definition |
|---|---|
| Task success rate | sub-goals_completed / total, averaged over held-out games |
| Steps to completion | median commands until success |
| Invalid action rate | % commands rejected by env grammar |
| Sample efficiency | success-rate curve over training episodes |
| Memory efficiency | episodic + semantic memory size over time |

### 6.2 Ablation matrix

| Config | Episodic stream | GA online reflection | Mamba h_t | Sleep + schemas | Question answered |
|---|:-:|:-:|:-:|:-:|---|
| **A. No-memory** | ❌ | ❌ | ❌ | ❌ | Floor sanity check |
| **B. GA baseline** | ✅ | ✅ | ❌ | ❌ | Reproduction |
| **C. GA + Mamba h_t** | ✅ | ✅ | ✅ | ❌ | Does SSM h_t alone help? |
| **D. GA + Sleep** | ✅ | ✅ | ❌ | ✅ | Does sleep alone help? |
| **E. Full** | ✅ | ✅ | ✅ | ✅ | Additive or synergistic? |

### 6.3 Statistical protocol

- **3 seeds per config minimum**, 5 if compute permits.
- Each seed = different game pool seeds + different LLM sampling seed.
- Report **median + IQR**, not mean ± std (LLM outputs are non-Gaussian).
- A comparison only counts if IQR bands do not overlap.
- Total compute: ~90 hours continuous (5 × 3 × 6).

### 6.4 Success criteria

| Outcome | Threshold |
|---|---|
| Strong | E beats B by ≥10% absolute on held-out success rate; non-overlapping IQR; clean ablation showing both Mamba and Sleep contribute (E > D > B and E > C > B). |
| Modest | E beats B on at least one metric (e.g., sample efficiency) with clean explanation. |
| Negative (still valid) | AHMC components don't help; rigorous diagnostic analysis of why. |

A well-executed negative result is preferred over a sloppy positive one.

### 6.5 Artifacts per run

- `runs/<config>/<seed>/episodes.jsonl` — per-episode metrics.
- `runs/<config>/<seed>/schemas.jsonl` — schema creation and usage log.
- `runs/<config>/<seed>/traces/episode_*.log` — full LLM I/O for sampled episodes.

---

## 7. Week-by-week breakdown

### Week 1 — Foundation
- **Day 1**: Conda env, CUDA 13 verified, dependencies pinned. Skim Dreamer + GA + MemGPT + Mamba papers (4 hrs).
- **Day 2–3**: DeepSeek-R1-Distill-32B at NVFP4 via TensorRT-LLM (fallback: vLLM + AWQ).
- **Day 3**: Mamba-2 370M producing h_t vectors.
- **Day 4**: TextWorld installed; 300 games generated and pickled.
- **Day 5**: Perceiver, actor, episode runner skeleton.
- **Day 6–7**: Config A (no-memory) end-to-end on cooking; first baseline numbers.

**Checkpoint:** model serving + env + no-memory baseline all working. Triage if not.

### Week 2 — GA reproduction (Config B)
- **Day 8**: Memory stream + importance scoring.
- **Day 9**: Retrieval (composite score, top-K).
- **Day 10**: Online reflection (every K=20 observations).
- **Day 11**: Planner integration.
- **Day 12**: First Config B run on cooking; must beat Config A or debug.
- **Day 13**: Prompt iteration (1-day cap).
- **Day 14**: Full Config A + B runs on all 3 families, 1 seed.

**Checkpoint:** GA reproduction beats no-memory on ≥1 family.

### Week 3 — Novel contributions (Configs C, D, E)
- **Day 15**: Mamba h_t module.
- **Day 16**: h_t into retrieval + planner → **Config C runnable**.
- **Day 17**: Schema dataclass + storage + retrieval.
- **Day 18**: Sleep pipeline end-to-end on week-2 data.
- **Day 19**: Schema retrieval into planner → **Config D runnable**.
- **Day 20**: Launch Configs C, D, E (1 seed each).
- **Day 21**: First results in; qualitative pass on 10 sampled schemas.

**Checkpoint:** all 5 configs run end-to-end at least once.

### Week 4 — Ablation, analysis, writeup
- **Day 22**: Launch full ablation (5 × 3 = 15 runs).
- **Day 23**: Build `analyze.py` while runs execute.
- **Day 24**: First completed runs analyzed; ablation table + sample-efficiency plot.
- **Day 25**: Qualitative analysis of 30 traces; pull example schemas.
- **Day 26**: Draft writeup (~3000 words).
- **Day 27**: Polish writeup; finalize repo.
- **Day 28**: **Buffer.** Reruns, polish, future-work expansion. Do not add features.

### Cut policy (in order)

If behind schedule, cut in this order:

1. Drop coin-collector family.
2. Reduce seeds from 3 to 2.
3. Drop Config A (no-memory floor).
4. Reduce episodes from 80 to 50 per family.
5. Drop interleaved evaluation; use sequential blocks only.

If cutting >3 items, extend to a 5th week rather than ship a degraded result.

### Cannot be cut

- The 5-config ablation structure (reduce seeds, not configs).
- Held-out evaluation games.
- The writeup.

### LOC estimate

| Layer | LOC | Week |
|---|---|---|
| Env wrappers + game generators | ~300 | 1 |
| Perceiver / actor / runner | ~250 | 1 |
| Memory stream + retrieval + reflection (GA) | ~400 | 2 |
| Mamba h_t module | ~150 | 3 |
| Sleep pipeline + schema memory | ~750 | 3 |
| Evaluation + analysis | ~400 | 4 |
| **Total** | **~2250 LOC** | |

---

## 8. Risks

### 8.1 Technical risks

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| NVFP4 setup pain on Blackwell | Medium | High | Fallback to vLLM + AWQ-int4 by end of day 3. |
| DeepSeek-R1 `<think>` traces blow context | High | Medium | Strip thinking tokens; cap `max_thinking_tokens=512`. |
| TextWorld dep hell | High | Low | Fixed `requirements.txt`, fresh conda env. |
| mamba-ssm CUDA 13 incompat | Medium | Medium | Build from source; fallback to pure-PyTorch S4. |
| Disk overflow (150 GB free) | High | High | Symlink HF cache to external NVMe; log rotation; pre-run disk check. |
| Episode wall-time > 2 min | Medium | High | Profile day 7; combine perceiver+actor calls if needed. |
| Run crashes lose hours | Medium | High | Episode-level checkpointing mandatory before long runs. |

### 8.2 Conceptual risks

1. **Schemas might be useless.** Detection: day-21 qualitative pass. Fallback: simpler typed-reflection variant.
2. **TextWorld tasks might not transfer.** Detection: if Config B doesn't beat Config A by ≥5% on day 12. Mitigation: harder variants; reframe project as characterizing when memory helps.
3. **Mamba h_t may be uninformative.** Detection: Config C ≈ Config B. Mitigation: try alternative aggregation strategies (mean-pool vs last-hidden vs attention-pool); report the winner.
4. **Aggressive pruning may delete useful memories.** Detection: optional "no-prune" ablation in buffer time. Mitigation: conservative thresholds.

### 8.3 Scientific limitations (disclose, do not fix)

- Single-model results (DeepSeek-R1-Distill-Qwen-32B only).
- TextWorld only; no claim about other domains.
- 3 seeds is the minimum credible bar; report honestly when IQR overlap.
- No comparison to specialized DRL baselines.
- 240 episodes is too short for true lifelong-learning claims.

---

## 9. Open questions (decide during implementation)

Decisions logged in `decisions.md` with one-line rationale per choice:

- Retrieval weights α (text similarity), β (h_t similarity), γ (recency), δ (importance).
- Top-K for memory retrieval; top-J for schema retrieval.
- Sleep cadence N (default 10 episodes; may tune).
- Pruning thresholds (importance cutoff, schema-confidence cutoff, age cutoff).
- Schema confidence update rule (simple counting vs Bayesian vs EMA).
- Mamba aggregation (last hidden state vs mean-pool vs attention-pool).
- Schema exposure (inline text in prompt vs tool-call interface).
- Reflection cadence (fixed K-step vs LLM-triggered).

---

## 10. Future work (deferred, explicitly out of scope)

- **Causal abstraction** (Pearl, do-calculus, interventional learning).
- **Active inference** (free energy principle, Friston-style).
- **3D / embodied environments** (Habitat, AI2-THOR, IsaacGym).
- **Generalization to a held-out 4th task family.**
- **Cross-model evaluation** (multiple LLMs).
- **Long-horizon lifelong learning** (1000+ episodes).
- **Comparison to DRL/RL leaderboard baselines** (e.g., LeDeepChef on cooking).
- **Multi-agent scenarios.**
- **Any training or fine-tuning** (everything stays frozen).
- **SSMs replacing the LLM** (Mamba is auxiliary, not primary).
- **Production deployment** (inference cost, real-time use).

---

## 11. Definition of done

Project is complete when **all** are true:

1. All 5 configs ran successfully with ≥3 seeds (or documented cuts per the cut policy).
2. Ablation table + sample-efficiency plot exist in `runs/figures/`.
3. README explains how to reproduce.
4. Writeup draft (~3000 words, blog-post quality) exists.
5. `decisions.md` captures tuning choices made during implementation.
6. Repo is public-ready (clean structure, install instructions, no secrets).

---

## 12. References

- Park, J. S., et al. (2023). *Generative Agents: Interactive Simulacra of Human Behavior.* UIST 2023.
- Hafner, D., et al. (2019). *Dream to Control: Learning Behaviors by Latent Imagination.* arXiv:1912.01603.
- Hafner, D., et al. (2023). *Mastering Diverse Domains through World Models* (DreamerV3). arXiv:2301.04104.
- Dao, T., & Gu, A. (2024). *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (Mamba-2). ICML 2024.
- Packer, C., et al. (2023). *MemGPT: Towards LLMs as Operating Systems.* arXiv:2310.08560.
- McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). *Why there are complementary learning systems in the hippocampus and neocortex.* Psychological Review.
- DeepSeek-AI (2025). *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.*
- Côté, M.-A., et al. (2018). *TextWorld: A Learning Environment for Text-based Games.*
