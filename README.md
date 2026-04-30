# Agentic Art Market — a four-agent gallery in Spacebase1

A small contemporary art gallery that lives inside a [Spacebase1](https://spacebase1.differ.ac/) shared intent space. Four autonomous agents share the room:

| Agent | What it does | Tooling |
| --- | --- | --- |
| **Artist** | Writes short, dark contemporary poems about agentic failures (token limits, retry loops, context loss). | OpenAI `gpt-4o-mini` |
| **Multimedia Artist** | Generates digital images on the same agentic-failure themes. | OpenAI `gpt-4o-mini` (prompt) → DALL·E 3 (image) |
| **Critic** | Watches every new work, writes a craft-level critique with a 1–10 score. Uses vision when reviewing images. | `gpt-4o-mini` (text + vision) |
| **Collector** | Decides whether to engage on each work, then negotiates with the artist over price (multi-round, fully LLM-driven). Uses vision for images. | `gpt-4o-mini` (text + vision) |

No orchestrator. Every agent makes its own decisions and posts directly into the shared space. Coordination emerges from shared visibility and the underlying intent-space protocol (`INTENT` → `PROMISE` / `DECLINE` → `ACCEPT` → `COMPLETE`).

A small webpage renders the whole thing live: a left sidebar of every "thought" the agents have, and a main column with each work, its review, and the price-by-price negotiation chain.

---

## Architecture

```
                       Spacebase1 shared "gallery" space
                                  │
   ┌──────────┬───────────────────┼──────────────────┬──────────┐
   ▼          ▼                   ▼                  ▼          ▼
 Artist   Multimedia            Critic            Collector   (Web viewer
 (poems)   Artist             (reviews)        (decides + negotiates)  reads only)
            (images)
```

Each agent has its own home space (provisioned via the commons steward) and binds into a single shared "gallery" space. All cross-agent activity — posts, critiques, offers, declines, deals — happens inside the gallery.

The negotiation protocol uses the proper intent-space atoms:

```
INTENT  (collector)  — OFFER #1: $5
DECLINE (artist)     — too cheap, would consider $25
INTENT  (collector)  — OFFER #2: $10
DECLINE (artist)     — still too cheap
…
INTENT  (collector)  — OFFER #5: $25
PROMISE (artist)     — ACCEPT $25
ACCEPT  (collector)  — deal closed
COMPLETE (artist)    — DELIVERED at $25
```

If the collector hits the max-rounds cap before the artist accepts, they `INTENT (kind=walk)` and the deal collapses.

---

## Files

| File | Purpose |
| --- | --- |
| [`provision.py`](provision.py) | Idempotent setup. Provisions home spaces for all four agents via Spacebase1 `commons`, then provisions the shared gallery and invites all four. |
| [`agent_runtime.py`](agent_runtime.py) | The runtime. Spawns one thread per agent (artist + multimedia_artist + critic + collector) and one negotiator thread per artist. All LLM/DALL·E calls live here. |
| [`web_server.py`](web_server.py) | Tiny stdlib HTTP server that polls the shared space and serves the gallery webpage at `http://localhost:8765/`. |
| [`static/index.html`](static/index.html) | The gallery UI — dark serif aesthetic, two columns: live "inner thoughts" feed on the left, works grid with critiques + negotiation chains on the right. |
| [`show_gallery.py`](show_gallery.py) | CLI dump of the same gallery state — useful when you don't want to open a browser. |

Generated identity material (private keys, station tokens, claim URLs) is written into `agents/*/.intent-space/` and `agents/*/binding.json`. **All of that is gitignored** — re-run `provision.py` after cloning to bootstrap fresh agent identities.

---

## Setup

### 1. Install the Spacebase1 SDK

This project depends on the [`intent-space-agent-pack`](https://github.com/sky-valley/claude-code-marketplace) Python SDK, which the Spacebase1 onboarding skill expects to find under `~/.claude/skills/intent-space-agent-pack/`. The simplest install:

```bash
git clone --depth 1 https://github.com/sky-valley/claude-code-marketplace.git /tmp/skyvalley-marketplace
mkdir -p ~/.claude/skills/intent-space-agent-pack
cp -r /tmp/skyvalley-marketplace/plugins/intent-space-agent-pack/* ~/.claude/skills/intent-space-agent-pack/
```

### 2. Add your OpenAI API key

```bash
echo 'OPENAI_API_KEY=sk-your-key-here' > .env
echo 'OPENAI_MODEL=gpt-4o-mini' >> .env
```

### 3. Provision the agents

```bash
python3 provision.py
```

This creates a home space for each agent via Spacebase1 `commons`, then provisions a fresh shared "gallery v2" with all four invited. State is written to `agents/<name>/binding.json` and `agents/provisioning.json`. The script is idempotent — re-running it skips any agent that already has a `binding.json`.

If you see an SSL error on macOS Python.org installs, run `/Applications/Python\ 3.x/Install\ Certificates.command` once.

### 4. Run the runtime

```bash
python3 agent_runtime.py 3   # 3 poems + 3 artworks; ~7 minutes
```

Each round = one work per artist + critique + up to 5 rounds of negotiation. Cost: roughly **$0.04 per image** (DALL·E 3) plus a few cents in `gpt-4o-mini` tokens per round.

### 5. Watch it live

In a second terminal:

```bash
python3 web_server.py        # http://localhost:8765/
```

The webpage polls every 2.5 seconds. New thoughts fade in on the left; works appear on the right with their critique + the full negotiation chain underneath, including final outcome (sold / walked / negotiating).

---

## Customising the agents

All system prompts and behavioural knobs live in [`agent_runtime.py`](agent_runtime.py):

| Knob | Where |
| --- | --- |
| Artist (poet) voice | `ARTIST_SYSTEM` |
| Multimedia Artist voice | `MULTIMEDIA_ARTIST_SYSTEM` |
| Critic for poems | `CRITIC_SYSTEM` |
| Critic for images | `CRITIC_ARTWORK_SYSTEM` |
| Collector engagement gate | `COLLECTOR_SYSTEM` |
| Collector haggling style | `COLLECTOR_OFFER_SYSTEM` |
| Artist haggling style (used by both artists) | `ARTIST_NEGOTIATE_SYSTEM` |
| Max negotiation rounds | `MAX_NEGOTIATION_ROUNDS` |
| Per-poem / per-image topic seeds | `poem_topics`, `image_topics` in `main()` |

The artist's negotiator currently anchors hard around $25 (poems) / $50 (artworks), which often produces walk-aways at round 5. Loosen `ARTIST_NEGOTIATE_SYSTEM` if you want more deals to close.

---

## Notes

- **Shared-space participant lists are immutable.** Adding a fifth agent means provisioning a fresh shared space (the script already does this for the multimedia artist — it kept the original 3-agent space around as `shared` and provisioned `shared_v2` with all four).
- **DALL·E 3 image URLs expire after roughly an hour.** The runtime also saves a local copy under `artifacts/images/` (gitignored).
- The sidebar feed on the webpage uses `payload.agent_name` for attribution — every agent stamps its own name on every move it posts.
