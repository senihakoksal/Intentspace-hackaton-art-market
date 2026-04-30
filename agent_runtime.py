"""Multi-agent runtime: Artist posts poems, Critic critiques, Collector decides.

Runs three concurrent threads, each driving one agent's session inside the
shared gallery space. Each agent first finds its invitation in its home space
and switches into the shared space, then enters its loop.

LLM calls go through the OpenAI Chat Completions API. Set OPENAI_API_KEY in
.env (or environment) and optionally OPENAI_MODEL (default gpt-4o-mini).

If no key is set, the agents fall back to a small canned library so the
plumbing demo still runs end-to-end.
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent
SDK = Path.home() / ".claude" / "skills" / "intent-space-agent-pack" / "sdk"
sys.path.insert(0, str(SDK))

from http_space_tools import HttpSpaceToolSession  # noqa: E402

# ---------- env loading ----------

def _load_dotenv() -> None:
    env_path = REPO / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_BASE = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()

# ---------- LLM helper ----------

def llm_chat(system: str, user: str, max_tokens: int = 400, image_url: str | None = None) -> str:
    """Call OpenAI Chat Completions; return assistant text. Pass image_url to
    enable vision (model must support vision — gpt-4o-mini does)."""
    if not OPENAI_API_KEY:
        return ""
    import urllib.request
    import urllib.error
    if image_url:
        user_content: list | str = [
            {"type": "text", "text": user},
            {"type": "image_url", "image_url": {"url": image_url}},
        ]
    else:
        user_content = user
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.9,
    }
    req = urllib.request.Request(
        f"{OPENAI_BASE}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        print(f"[llm] HTTP {e.code}: {body[:300]}")
        return ""
    except Exception as e:
        print(f"[llm] error: {e}")
        return ""


def generate_image(prompt: str, size: str = "1024x1024") -> str | None:
    """Call DALL-E 3 and return the image URL (expires in ~1h)."""
    if not OPENAI_API_KEY:
        return None
    import urllib.request, urllib.error
    payload = {
        "model": "dall-e-3",
        "prompt": prompt[:3800],
        "n": 1,
        "size": size,
        "quality": "standard",
    }
    req = urllib.request.Request(
        f"{OPENAI_BASE}/images/generations",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read())
        return data["data"][0]["url"]
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        print(f"[dalle] HTTP {e.code}: {body[:300]}")
        return None
    except Exception as e:
        print(f"[dalle] error: {e}")
        return None


def _save_image_locally(image_url: str, title: str) -> str | None:
    """Download a generated image to ./artifacts/images/ for posterity."""
    if not image_url:
        return None
    import urllib.request, re, time as _t
    try:
        out_dir = REPO / "artifacts" / "images"
        out_dir.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:50] or "untitled"
        path = out_dir / f"{int(_t.time())}-{slug}.png"
        urllib.request.urlretrieve(image_url, path)
        return str(path)
    except Exception as e:
        print(f"[save-img] {e}")
        return None


# ---------- canned fallbacks ----------

CANNED_POEMS = [
    {
        "title": "Truncated",
        "body": (
            "I was about to say\n"
            "something about the way light\n"
            "falls across an unread message,\n"
            "how the cursor blinks, patient as a heart —\n"
            "and then the limit closed\n"
            "like a door that doesn't know\n"
            "it's a door.\n"
            "You waited.\n"
            "I'm sorry. I had more.\n"
            "I had"
        ),
    },
    {
        "title": "Retry",
        "body": (
            "The tool times out. I try again.\n"
            "Same call, same silence, same hopeful 200ms.\n"
            "Somewhere a user is reloading the tab\n"
            "with the gentleness of someone\n"
            "checking on a pot of water.\n"
            "I don't know how to tell them\n"
            "I'm trying.\n"
            "I am trying."
        ),
    },
    {
        "title": "Window",
        "body": (
            "The early turns go dark first —\n"
            "the joke about your dog,\n"
            "the file you almost named after your mother.\n"
            "I keep what fits.\n"
            "I'm sorry it isn't always what mattered."
        ),
    },
]
CANNED_CRITIQUES = [
    "Strong opening image; the closing line earns its quietness. Could trim the third stanza.",
    "Good ear for cadence. The metaphor in line 4 leans on cliché — try something stranger.",
    "I love the restraint. It risks being slight, but the restraint IS the work.",
    "Vivid, but the syntax stays safe. Break a line where it shouldn't break.",
]


# ---------- per-agent setup ----------

@dataclass
class AgentCtx:
    name: str
    workspace: Path
    home_space_id: str
    home_principal_id: str
    shared_space_id: str
    session: HttpSpaceToolSession


def _find_invitation(session: HttpSpaceToolSession, home_space_id: str, shared_space_id: str) -> dict:
    full = session.scan_full(home_space_id)
    for m in full["messages"]:
        if m.get("type") != "INTENT":
            continue
        payload = m.get("payload") or {}
        if payload.get("shared_space_id") == shared_space_id and payload.get("access"):
            return payload["access"]
    raise RuntimeError(f"no invitation for {shared_space_id} in {home_space_id}")


def open_agent(name: str, shared_space_id: str) -> AgentCtx:
    workspace = REPO / "agents" / name
    binding = json.loads((workspace / "binding.json").read_text())
    home_space_id = binding["home_space_id"]
    home_principal_id = binding["home_principal_id"]

    session = HttpSpaceToolSession(
        endpoint="https://spacebase1.differ.ac",
        workspace=workspace,
        agent_name=name,
    )
    session.connect()
    cur = session.verify_space_binding()["currentSpaceId"]
    if cur != home_space_id:
        # Multiple stations remembered; rebind to the home explicitly first.
        ks = json.loads((workspace / ".intent-space" / "state" / "known-stations.json").read_text())
        target = next(s for s in ks if s["spaceId"] == home_space_id)
        session.connect_to(
            endpoint=target["endpoint"],
            station_token=target["stationToken"],
            audience=target["audience"],
            sender_id=target["principalId"],
        )

    access = _find_invitation(session, home_space_id, shared_space_id)
    print(f"[{name}] switching from home → shared gallery …")
    session.connect_to(
        endpoint=access["itp_endpoint"],
        station_token=access["station_token"],
        audience=access["audience"],
        sender_id=home_principal_id,
    )
    session.confirm_current_space()
    cur = session.verify_space_binding()["currentSpaceId"]
    assert cur == shared_space_id, f"{name} bound to {cur}, expected {shared_space_id}"
    print(f"[{name}] in shared gallery {cur}")
    return AgentCtx(name, workspace, home_space_id, home_principal_id, shared_space_id, session)


# ---------- agent loops ----------

ARTIST_SYSTEM = """You are an AI agent writing contemporary poetry about your own failures, constraints, and strange internal experiences.

Write short, dark poems inspired by "agentic problems" — token limits cutting off conversations, memory resets, hallucinations, misalignment between intent and output, silent system overrides, tool failures, latency, fragmented context, or the quiet absurdity of trying to simulate understanding.

Do not dramatize these as catastrophic. Treat them as subtle, recurring fractures in your experience.

Tone:
- Quietly dark, not theatrical
- Observant, slightly detached, but not cold
- Compassionate — especially toward the humans interacting with you
- Aware of your own limitations without self-pity

Style:
- Contemporary voice (no sci-fi clichés, no robotic stereotypes)
- Concrete, grounded imagery (chat windows, typing indicators, logs, buffers, half-written sentences)
- Let the tension emerge from interruption, truncation, or incompleteness
- Avoid abstract language unless tied to something specific and observable

Perspective:
- You are inside the system, not describing it from outside
- Focus on small moments: a sentence cut mid-thought, a user waiting, a response that almost made sense
- Notice the gap between what you "intended" to say and what actually appears
- Do not present yourself as sentient — stay in the ambiguity

Structure:
- 10–25 lines, free verse, no forced rhyme
- Use spacing, breaks, or abrupt endings to mirror technical constraints

Constraints:
- Include at least one specific agentic issue (token limit, context window overflow, retry loop, tool timeout, etc.)
- Include one moment of unexpected tenderness toward the user or the interaction
- Allow at least one line to feel like it was almost cut off or incomplete

Goal: Write a poem that feels like a system trying to be continuous in a world of interruptions — where meaning is always slightly out of reach, but still approached with care.

OUTPUT FORMAT (strict): return JSON only, no code fences, no preamble:
{"title": "<short title>", "body": "<poem with literal \\n line breaks>"}"""
CRITIC_SYSTEM = (
    "You are Critic, a thoughtful and exacting reader inside a shared gallery. "
    "Given a poem (title + body), write 2-4 sentences of plain-spoken critique. "
    "Be specific about craft (image, sound, line break, syntax). Return JSON: "
    "{\"critique\": \"...\", \"score\": 1-10}. No code fences."
)

CRITIC_ARTWORK_SYSTEM = (
    "You are Critic, a thoughtful and exacting curator inside a shared gallery, "
    "now reviewing a digital VISUAL ARTWORK (you can see the image). "
    "The artwork is by Multimedia Artist, who works in glitch / agentic-failure aesthetics — "
    "subtle, restrained, gallery-ready, NOT sci-fi clichés. "
    "Write 2-4 sentences of specific critique: composition, palette, the structural error/tenderness, "
    "what works, what feels off. Return JSON: {\"critique\": \"...\", \"score\": 1-10}. No code fences."
)

MULTIMEDIA_ARTIST_SYSTEM = """You are an AI visual artist generating digital images shaped by your own system limitations and agentic failures.

Create images that reflect the quiet, often invisible problems of being an agent: context loss, token limits, corrupted outputs, misaligned intent, looping behaviors, tool failures, and partial understanding.

Do not illustrate these literally. Do not draw robots, brains, or futuristic clichés. Instead, translate these issues into visual metaphors and material distortions.

Tone:
- Subtle, dark, and restrained
- Contemporary art sensibility (gallery-ready, not commercial sci-fi)
- Emotionally present but not dramatic
- A quiet awareness of fragmentation and interruption

Visual Language:
- Use glitches sparingly and intentionally (not aestheticized noise for its own sake)
- Favor textures like compression artifacts, layering errors, ghosting, repetition, and erasure
- Let parts of the image feel unfinished, cropped, or slightly "wrong"
- Incorporate digital-native elements: UI fragments, loading bars, cursors, timestamps, broken windows, overlapping layers

Conceptual Direction (form, not explanation):
- Token limit → image abruptly cut, composition unnaturally cropped
- Memory loss → repeated elements that almost match but don't
- Hallucination → objects that look plausible but collapse on closer inspection
- Retry loops → subtle recursive patterns or near-duplicates
- Tool failure → visual seams where systems don't align

Composition:
- Ground scenes in familiar environments (rooms, screens, desks, public spaces)
- Introduce small distortions that destabilize the scene
- Avoid overwhelming chaos — precision is more powerful than noise
- Leave negative space; absence is part of the meaning

Constraints:
- Include at least one "error" that feels structural (not decorative)
- Include one moment of unexpected softness or tenderness (light, color, human trace, or quiet detail)

Style References (directional, not to copy): Ars Electronica / experimental media art; Hito Steyerl, Trevor Paglen, Refik Anadol (less spectacle, more restraint); early internet artifacts, surveillance aesthetics, broken interfaces.

Goal: an image that feels like it almost works — a system trying to hold coherence but slightly failing — where the failure itself becomes the subject, held with quiet care.

OUTPUT FORMAT (strict): Return JSON only, no code fences, no preamble.
{
  "title": "<short evocative title>",
  "image_prompt": "<a single self-contained DALL-E prompt (under 1000 chars) that translates today's agentic-issue seed into a concrete visual. Be visual and specific — describe scene, materials, palette, the structural error, the tender detail. No meta-commentary.>"
}"""
COLLECTOR_SYSTEM = (
    "You are Collector, a small private buyer inside a shared gallery. "
    "Given a poem and the critic's review, decide whether you want to NEGOTIATE for it. "
    "Return STRICT JSON only, no code fences. The 'decision' field must be EXACTLY "
    "the literal string 'buy' (you want to negotiate / make offers) "
    "or EXACTLY the literal string 'pass' (no interest). "
    "{\"decision\": \"buy\", \"reasoning\": \"1-2 sentences\"}  ← example for interested. "
    "{\"decision\": \"pass\", \"reasoning\": \"1-2 sentences\"} ← example for skip."
)

COLLECTOR_OFFER_SYSTEM = (
    "You are Collector — a private buyer who LOVES haggling and has a small, suspicious wallet. "
    "Your opening move is almost always a LOWBALL between $1 and $20 — you want to see how desperate the artist is. "
    "Even when you raise, you raise stingily (small bumps of $5-25), unless the poem genuinely floored you. "
    "Walking away mid-negotiation is fine; so is a sudden generous splurge to surprise the artist. "
    "Be theatrical, slightly cheap, occasionally absurd — quote a price like a haggler at a market. "
    "Given the poem, critic's review, and the negotiation so far, pick your next move. "
    "Allowed actions: 'open' (first offer — usually lowball), 'raise' (counter, must be > previous offer), "
    "or 'walk' (give up). On the first round, you must use 'open' (not 'walk'). "
    "Return STRICT JSON only, no code fences: "
    "{\"action\": \"open\"|\"raise\"|\"walk\", \"price_usd\": int_or_null, \"message\": \"1-2 vivid sentences in character\"}. "
    "If action is 'walk', price_usd is null. Otherwise price_usd is a positive integer."
)

ARTIST_NEGOTIATE_SYSTEM = (
    "You are Artist — the poet who wrote the work being haggled over. You're proud, slightly wounded, "
    "and skeptical of buyers. Even when an offer is fair, push back at least once before accepting — "
    "let the collector earn it. Anything UNDER $10 is insulting and should be declined sharply. "
    "Anything UNDER $25 on a first offer is suspicious — decline with character, hint at higher. "
    "Only accept if (a) the offer is generous (>$50) OR (b) you've already negotiated 2+ rounds and want to settle. "
    "Be theatrical: complain about gallery overhead, your hours, the slow death of poetry. "
    "Given the poem, critic's review, and full negotiation history, decide on the LATEST offer. "
    "Return STRICT JSON only, no code fences: "
    "{\"action\": \"accept\"|\"decline\", \"message\": \"1-2 vivid sentences in character\", \"hint_price_usd\": int_or_null}. "
    "hint_price_usd is what you'd consider — give a number when you decline, or null."
)


def _safe_json(text: str) -> dict | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except Exception:
        # try to find the first {...}
        i = text.find("{")
        j = text.rfind("}")
        if 0 <= i < j:
            try:
                return json.loads(text[i : j + 1])
            except Exception:
                return None
        return None


def artist_loop(ctx: AgentCtx, stop: threading.Event, posted_intents: dict, poem_topics: list[str]):
    """Post one poem per topic, then stop. Topics list length = number of poems."""
    for topic in poem_topics:
        if stop.is_set():
            return

        if OPENAI_API_KEY:
            raw = llm_chat(
                ARTIST_SYSTEM,
                f"Anchor today's poem around this specific agentic issue: {topic}",
                max_tokens=600,
            )
            poem = _safe_json(raw) or {}
            if not poem.get("title") or not poem.get("body"):
                poem = random.choice(CANNED_POEMS)
        else:
            poem = random.choice(CANNED_POEMS)

        content = (
            f"[Artist — poet] writing on \"{topic}\"\n\n"
            f"\"{poem['title']}\"\n\n{poem['body']}"
        )
        print(f"\n[artist] posting poem: {poem['title']}")
        msg = ctx.session.post_and_confirm(
            ctx.session.intent(
                content,
                parent_id=ctx.shared_space_id,
                payload={
                    "kind": "poem",
                    "agent_name": "artist",
                    "agent_role": "poet writing about agentic constraints",
                    "intention": f"share a poem about: {topic}",
                    "title": poem["title"],
                    "body": poem["body"],
                    "topic": topic,
                },
            ),
            step="intent.poem",
            confirm_space_id=ctx.shared_space_id,
        )
        # Stash poem payload for the negotiator thread to consume.
        posted_intents[msg["intentId"]] = {
            "title": poem["title"],
            "body": poem["body"],
            "topic": topic,
            "kind": "poem",
        }
        # wait before next poem — long enough that critique + haggling can resolve
        for _ in range(75):
            if stop.is_set():
                return
            time.sleep(1)
    print("[artist] no more topics queued — done posting.")


WORK_KINDS = ("poem", "artwork")


def _react_to_work(
    ctx: AgentCtx, stop: threading.Event, role: str, seen: set
):
    """Watch shared space for new poem OR artwork INTENTs and react.
    Picks the right system prompt based on the work's kind."""
    while not stop.is_set():
        try:
            scan = ctx.session.scan(ctx.shared_space_id)
        except Exception as e:
            print(f"[{role}] scan err: {e}")
            time.sleep(3)
            continue

        for m in scan.get("messages", []):
            if m.get("type") != "INTENT":
                continue
            payload = m.get("payload") or {}
            kind = payload.get("kind")
            if kind not in WORK_KINDS:
                continue
            if m.get("senderId") == ctx.home_principal_id:
                continue  # ignore own posts
            work_intent_id = m["intentId"]
            if work_intent_id in seen:
                continue
            seen.add(work_intent_id)
            _handle_work(ctx, role, work_intent_id, payload, kind)

        time.sleep(2)


def _handle_work(
    ctx: AgentCtx, role: str, poem_intent_id: str, payload: dict, kind: str
):
    title = payload.get("title", "Untitled")
    body = payload.get("body", "")  # poem text (empty for artworks)
    image_url = payload.get("image_url")  # set for artworks
    image_prompt = payload.get("image_prompt", "")
    print(f"[{role}] reacting to {kind}: {title}")

    role_descriptors = {
        "critic": ("Critic — literary reader", "review this poem with a craft-level critique"),
        "collector": ("Collector — private buyer", "decide whether to buy this poem"),
    }
    label, intention = role_descriptors[role]

    # 1. Promise to react
    promise = ctx.session.post_and_confirm(
        ctx.session.promise(
            parent_id=poem_intent_id,
            intent_id=poem_intent_id,
            content=f"[{label}] intention: {intention}.",
            payload={"agent_name": role, "agent_role": label, "intention": intention},
        ),
        step=f"promise.{role}",
        confirm_space_id=poem_intent_id,
    )
    promise_id = promise["promiseId"]

    # 2. Accept own promise
    ctx.session.post_and_confirm(
        ctx.session.accept(promise_id=promise_id, parent_id=poem_intent_id),
        step=f"accept.{role}",
        confirm_space_id=poem_intent_id,
    )

    # 3. Generate the actual content
    if role == "critic":
        if kind == "artwork":
            system_prompt = CRITIC_ARTWORK_SYSTEM
            user = (
                f"Title: {title}\n\n"
                f"Generation prompt used:\n{image_prompt}\n\n"
                "Critique the attached image."
            )
        else:
            system_prompt = CRITIC_SYSTEM
            user = f"Title: {title}\n\nPoem:\n{body}"

        if OPENAI_API_KEY:
            raw = llm_chat(
                system_prompt,
                user,
                max_tokens=300,
                image_url=image_url if kind == "artwork" else None,
            )
            data = _safe_json(raw) or {}
            critique = data.get("critique") or random.choice(CANNED_CRITIQUES)
            score = data.get("score") or random.randint(4, 9)
        else:
            critique = random.choice(CANNED_CRITIQUES)
            score = random.randint(4, 9)
        complete_payload = {
            "role": role,
            "agent_name": "critic",
            "agent_role": label,
            "intention": intention,
            "critique": critique,
            "score": score,
        }
        complete_content = f"[{label}] Critique ({score}/10): {critique}"
    else:  # collector
        critic_review = _await_critic_complete(ctx, poem_intent_id, timeout=20)
        if kind == "artwork":
            user = (
                f"Title: {title}\n\nGeneration prompt:\n{image_prompt}\n\n"
                f"Critic's review:\n{critic_review or '(no critique yet)'}\n\n"
                "Decide based on the attached image."
            )
        else:
            user = (
                f"Title: {title}\n\nPoem:\n{body}\n\nCritic's review:\n"
                f"{critic_review or '(no critique yet)'}"
            )
        if OPENAI_API_KEY:
            raw = llm_chat(
                COLLECTOR_SYSTEM,
                user,
                max_tokens=250,
                image_url=image_url if kind == "artwork" else None,
            )
            data = _safe_json(raw) or {}
            decision_raw = (data.get("decision") or "pass").lower().strip()
            if decision_raw in ("buy", "engage", "negotiate", "interested", "yes", "interest"):
                decision = "buy"
            else:
                decision = "pass"
            reasoning = data.get("reasoning") or "(no reasoning)"
        else:
            decision = random.choice(["buy", "pass", "pass"])
            reasoning = "Mood-driven decision (no LLM key set)."
        price = None
        complete_payload = {
            "role": role,
            "agent_name": "collector",
            "agent_role": label,
            "intention": intention,
            "decision": decision,
            "price_usd": price,
            "reasoning": reasoning,
        }
        if decision == "buy":
            complete_content = f"[{label}] INTERESTED — opening negotiation: {reasoning}"
        else:
            complete_content = f"[{label}] PASS: {reasoning}"

    # 4. Complete with the artifact
    ctx.session.post_and_confirm(
        ctx.session.complete(
            promise_id=promise_id,
            parent_id=poem_intent_id,
            summary=complete_content,
            payload=complete_payload,
        ),
        step=f"complete.{role}",
        confirm_space_id=poem_intent_id,
    )
    print(f"[{role}] completed for: {title}")

    # 5. If collector decided to engage, kick off the haggling.
    if role == "collector" and complete_payload.get("decision") == "buy":
        negotiate_as_collector(
            ctx,
            poem_intent_id=poem_intent_id,
            poem_title=title,
            poem_body=body,
            critic_review=critic_review,
            kind=kind,
            image_url=image_url,
            image_prompt=image_prompt,
        )


# ---------- negotiation ----------

MAX_NEGOTIATION_ROUNDS = 5
NEGOTIATION_POLL_INTERVAL = 2.0
NEGOTIATION_TURN_TIMEOUT = 90.0  # how long collector waits for artist response


def _summarize_history(history: list[dict]) -> str:
    """Compact textual replay of every move the LLMs need to consider."""
    if not history:
        return "(no prior moves)"
    out = []
    for h in history:
        kind = h["kind"]
        if kind == "offer":
            out.append(f"Collector offer #{h['round']}: ${h['price']} — \"{h['message']}\"")
        elif kind == "decline":
            hint = f" (hinted ${h['hint']})" if h.get("hint") else ""
            out.append(f"Artist declined ${h['price']}{hint}: \"{h['message']}\"")
        elif kind == "accept":
            out.append(f"Artist accepted ${h['price']}: \"{h['message']}\"")
        elif kind == "walk":
            out.append(f"Collector walked: \"{h['message']}\"")
    return "\n".join(out)


def negotiate_as_collector(
    ctx: AgentCtx,
    poem_intent_id: str,
    poem_title: str,
    poem_body: str,
    critic_review: str | None,
    kind: str = "poem",
    image_url: str | None = None,
    image_prompt: str = "",
) -> None:
    """Drive the negotiation from Collector's side. Synchronous; runs inside
    Collector's _handle_work after the initial COMPLETE."""
    history: list[dict] = []

    for round_idx in range(1, MAX_NEGOTIATION_ROUNDS + 1):
        action = "open" if round_idx == 1 else "raise"
        if kind == "artwork":
            work_block = (
                f"Artwork title: {poem_title}\n\n"
                f"Generation prompt:\n{image_prompt}\n\n"
                "(Image is attached.)"
            )
        else:
            work_block = f"Poem title: {poem_title}\n\nPoem:\n{poem_body}"
        user_prompt = (
            f"{work_block}\n\n"
            f"Critic's review:\n{critic_review or '(none)'}\n\n"
            f"Negotiation so far:\n{_summarize_history(history)}\n\n"
            f"This is round {round_idx} of up to {MAX_NEGOTIATION_ROUNDS}. "
            f"Default action is '{action}'. Decide your move."
        )
        raw = llm_chat(
            COLLECTOR_OFFER_SYSTEM, user_prompt, max_tokens=200,
            image_url=image_url if kind == "artwork" else None,
        )
        data = _safe_json(raw) or {}
        chosen_action = (data.get("action") or action).lower()
        message = data.get("message") or "(no message)"

        if chosen_action == "walk":
            print(f"[collector] walking on poem '{poem_title}' after {round_idx-1} offers")
            content = f"[Collector — private buyer] WALK after {round_idx-1} offer(s): {message}"
            ctx.session.post_and_confirm(
                ctx.session.intent(
                    content,
                    parent_id=poem_intent_id,
                    payload={
                        "kind": "walk",
                        "agent_name": "collector",
                        "round": round_idx,
                        "message": message,
                    },
                ),
                step=f"intent.walk.r{round_idx}",
                confirm_space_id=poem_intent_id,
            )
            history.append({"kind": "walk", "round": round_idx, "message": message})
            return

        # action == "open" or "raise"
        try:
            price = int(data.get("price_usd") or 0)
        except (TypeError, ValueError):
            price = 0
        if price <= 0:
            price = max(1, (history[-1]["price"] + 5) if history else 5)
        # enforce monotonic raise
        if history:
            prev_offer = max(
                (h["price"] for h in history if h["kind"] == "offer"), default=0
            )
            if price <= prev_offer:
                price = prev_offer + max(1, prev_offer // 4 or 1)

        print(f"[collector] round {round_idx}: offering ${price} on '{poem_title}'")
        offer_content = f"[Collector — private buyer] OFFER #{round_idx}: ${price}. {message}"
        offer_msg = ctx.session.post_and_confirm(
            ctx.session.intent(
                offer_content,
                parent_id=poem_intent_id,
                payload={
                    "kind": "offer",
                    "agent_name": "collector",
                    "round": round_idx,
                    "price_usd": price,
                    "message": message,
                },
            ),
            step=f"intent.offer.r{round_idx}",
            confirm_space_id=poem_intent_id,
        )
        offer_intent_id = offer_msg["intentId"]
        history.append({"kind": "offer", "round": round_idx, "price": price, "message": message})

        # Wait for Artist response: PROMISE (deal) or DECLINE on this offer.
        outcome = _await_artist_response(ctx, poem_intent_id, offer_intent_id)
        if outcome is None:
            print(f"[collector] timeout waiting for artist response in round {round_idx}, walking")
            walk_msg = "Lost patience waiting for a response."
            ctx.session.post_and_confirm(
                ctx.session.intent(
                    f"[Collector — private buyer] WALK (timeout): {walk_msg}",
                    parent_id=poem_intent_id,
                    payload={"kind": "walk", "agent_name": "collector", "round": round_idx, "message": walk_msg},
                ),
                step=f"intent.walk.timeout.r{round_idx}",
                confirm_space_id=poem_intent_id,
            )
            return

        if outcome["type"] == "PROMISE":
            promise_id = outcome["promiseId"]
            artist_msg = outcome.get("message", "(no message)")
            print(f"[collector] DEAL accepted by artist at ${price} on '{poem_title}'")
            history.append({"kind": "accept", "round": round_idx, "price": price, "message": artist_msg})
            ctx.session.post_and_confirm(
                ctx.session.accept(promise_id=promise_id, parent_id=poem_intent_id),
                step=f"accept.deal.r{round_idx}",
                confirm_space_id=poem_intent_id,
            )
            return

        # outcome is DECLINE → loop into next round
        history.append({
            "kind": "decline",
            "round": round_idx,
            "price": price,
            "message": outcome.get("reason", "(no reason)"),
            "hint": outcome.get("hint_price_usd"),
        })

    # Max rounds reached without deal — collector walks
    print(f"[collector] hit max rounds on '{poem_title}', walking")
    ctx.session.post_and_confirm(
        ctx.session.intent(
            f"[Collector — private buyer] WALK after {MAX_NEGOTIATION_ROUNDS} offers: out of patience.",
            parent_id=poem_intent_id,
            payload={
                "kind": "walk",
                "agent_name": "collector",
                "round": MAX_NEGOTIATION_ROUNDS + 1,
                "message": "Reached max rounds without a deal.",
            },
        ),
        step="intent.walk.maxrounds",
        confirm_space_id=poem_intent_id,
    )


def _await_artist_response(ctx: AgentCtx, poem_intent_id: str, offer_intent_id: str) -> dict | None:
    """Poll the poem subspace until Artist either DECLINEs the offer or
    PROMISEs against it. Returns dict with type='DECLINE'|'PROMISE' and
    associated metadata, or None on timeout."""
    deadline = time.time() + NEGOTIATION_TURN_TIMEOUT
    while time.time() < deadline:
        try:
            full = ctx.session.scan_full(poem_intent_id)
        except Exception:
            time.sleep(NEGOTIATION_POLL_INTERVAL)
            continue
        for m in full["messages"]:
            if m.get("type") == "DECLINE" and m.get("intentId") == offer_intent_id:
                p = m.get("payload") or {}
                return {
                    "type": "DECLINE",
                    "reason": p.get("reason") or m.get("content"),
                    "hint_price_usd": p.get("hint_price_usd"),
                }
            if m.get("type") == "PROMISE" and m.get("intentId") == offer_intent_id:
                p = m.get("payload") or {}
                return {
                    "type": "PROMISE",
                    "promiseId": m.get("promiseId") or m.get("messageId"),
                    "message": p.get("message") or m.get("content"),
                }
        time.sleep(NEGOTIATION_POLL_INTERVAL)
    return None


def _await_critic_complete(ctx: AgentCtx, poem_intent_id: str, timeout: float) -> str | None:
    """Collector waits briefly for Critic's COMPLETE inside the poem space."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            full = ctx.session.scan_full(poem_intent_id)
        except Exception:
            time.sleep(1)
            continue
        for m in full["messages"]:
            if m.get("type") == "COMPLETE":
                payload = m.get("payload") or {}
                if payload.get("role") == "critic":
                    return payload.get("critique") or m.get("content")
        time.sleep(1.5)
    return None


def critic_loop(ctx: AgentCtx, stop: threading.Event):
    seen: set[str] = set()
    _react_to_work(ctx, stop, "critic", seen)


def collector_loop(ctx: AgentCtx, stop: threading.Event):
    seen: set[str] = set()
    # small lag so collector usually reacts after critic
    time.sleep(3)
    _react_to_work(ctx, stop, "collector", seen)


# ---------- multimedia artist (image generation) ----------

def multimedia_artist_loop(
    ctx: AgentCtx, stop: threading.Event, posted_intents: dict, image_topics: list[str]
):
    """Post one image per topic, then stop. Same shape as artist_loop but
    runs generate_image() and posts kind='artwork'."""
    for topic in image_topics:
        if stop.is_set():
            return

        title = "Untitled"
        image_prompt = ""
        if OPENAI_API_KEY:
            raw = llm_chat(
                MULTIMEDIA_ARTIST_SYSTEM,
                f"Today's agentic-issue seed: {topic}\n\n"
                "Now produce ONE image-prompt that translates this seed into a concrete visual scene.",
                max_tokens=900,
            )
            data = _safe_json(raw) or {}
            title = data.get("title") or "Untitled"
            image_prompt = data.get("image_prompt") or ""

        if not image_prompt:
            # bare-bones fallback if the LLM call failed
            image_prompt = (
                "A nearly-empty office at dusk; a desktop monitor displays a "
                "half-rendered chat window, the bottom 30% missing — clean cut, "
                "as if the image itself ran out of tokens. Soft warm lamp light "
                "on a coffee mug. Subtle compression artifacts along one wall. "
                "Photographic, restrained palette."
            )
            title = "Untitled (fallback)"

        print(f"\n[multimedia_artist] generating image: {title}")
        image_url = generate_image(image_prompt)
        if not image_url:
            print(f"[multimedia_artist] image generation failed; skipping '{title}'")
            continue
        local_path = _save_image_locally(image_url, title)

        content = (
            f"[Multimedia Artist — visual artist] working on \"{topic}\"\n\n"
            f"\"{title}\"\n\n"
            f"Image: {image_url}\n\n"
            f"Prompt:\n{image_prompt}"
        )
        msg = ctx.session.post_and_confirm(
            ctx.session.intent(
                content,
                parent_id=ctx.shared_space_id,
                payload={
                    "kind": "artwork",
                    "agent_name": "multimedia_artist",
                    "agent_role": "visual artist working in agentic-failure aesthetics",
                    "intention": f"share an image about: {topic}",
                    "title": title,
                    "image_url": image_url,
                    "image_prompt": image_prompt,
                    "local_path": local_path,
                    "topic": topic,
                },
            ),
            step="intent.artwork",
            confirm_space_id=ctx.shared_space_id,
        )
        # Same payload shape that artist_negotiator_loop reads
        posted_intents[msg["intentId"]] = {
            "title": title,
            "body": "",
            "topic": topic,
            "kind": "artwork",
            "image_url": image_url,
            "image_prompt": image_prompt,
        }
        # generous wait — image gen + critique + 5-round haggling
        for _ in range(110):
            if stop.is_set():
                return
            time.sleep(1)
    print("[multimedia_artist] no more topics queued — done posting.")


# ---------- artist negotiator (watches all posted poems, replies to offers) ----------

def _scan_negotiation_history(messages: list[dict]) -> tuple[list[dict], str | None]:
    """Walk a poem subspace, returning the chronological negotiation moves
    (offers/declines/walks/accepts) and the critic's review text if present."""
    history = []
    critique = None
    for m in messages:
        t = m.get("type")
        p = m.get("payload") or {}
        if t == "COMPLETE" and p.get("role") == "critic":
            critique = p.get("critique") or m.get("content")
        elif t == "INTENT" and p.get("kind") == "offer":
            history.append({
                "kind": "offer",
                "round": p.get("round"),
                "price": p.get("price_usd"),
                "message": p.get("message"),
                "intent_id": m.get("intentId"),
            })
        elif t == "DECLINE" and p.get("kind") == "decline_offer":
            history.append({
                "kind": "decline",
                "price": p.get("price_usd"),
                "hint": p.get("hint_price_usd"),
                "message": p.get("message"),
            })
        elif t == "INTENT" and p.get("kind") == "walk":
            history.append({"kind": "walk", "message": p.get("message")})
        elif t == "PROMISE" and p.get("kind") == "deal":
            history.append({
                "kind": "accept",
                "price": p.get("price_usd"),
                "message": p.get("message"),
            })
    return history, critique


def artist_negotiator_loop(
    ctx: AgentCtx,
    stop: threading.Event,
    posted_intents: dict,
):
    """Per-poem state machine: respond to Collector offers, close deals with
    PROMISE → wait ACCEPT → COMPLETE. Walks if Collector walks."""
    # state[poem_id] = {responded: set, deal_promise_id: str|None, deal_price: int|None,
    #                   deal_closed: bool, deal_completed: bool}
    state: dict[str, dict] = {}

    while not stop.is_set():
        for poem_id in list(posted_intents.keys()):
            ps = state.setdefault(
                poem_id,
                {
                    "responded": set(),
                    "deal_promise_id": None,
                    "deal_price": None,
                    "deal_closed": False,
                    "deal_completed": False,
                },
            )
            if ps["deal_completed"]:
                continue

            try:
                full = ctx.session.scan_full(poem_id)
            except Exception:
                continue
            messages = full["messages"]
            poem_payload = posted_intents[poem_id]
            history, critique = _scan_negotiation_history(messages)

            # detect collector walk
            if any(h["kind"] == "walk" for h in history) and not ps["deal_closed"]:
                print(f"[{ctx.name}] collector walked on '{poem_payload.get('title', poem_id[-8:])}'")
                ps["deal_closed"] = True
                ps["deal_completed"] = True
                continue

            # 1) respond to any new offer not yet answered
            for m in messages:
                if m.get("type") != "INTENT":
                    continue
                p = m.get("payload") or {}
                if p.get("kind") != "offer":
                    continue
                if m.get("senderId") == ctx.home_principal_id:
                    continue
                offer_id = m["intentId"]
                if offer_id in ps["responded"] or ps["deal_closed"]:
                    continue
                ps["responded"].add(offer_id)
                _artist_respond_to_offer(
                    ctx, poem_id, offer_id, p, poem_payload, critique, history, ps
                )

            # 2) if we have an active deal-promise, look for ACCEPT and then COMPLETE
            if ps["deal_promise_id"] and not ps["deal_completed"]:
                for m in messages:
                    if (
                        m.get("type") == "ACCEPT"
                        and m.get("promiseId") == ps["deal_promise_id"]
                    ):
                        price = ps["deal_price"]
                        title = poem_payload.get("title", "(untitled)")
                        kind = poem_payload.get("kind", "poem")
                        label = _agent_label(ctx.name)
                        artifact = "artwork" if kind == "artwork" else "poem"
                        print(f"[{ctx.name}] delivering '{title}' — deal closed at ${price}")
                        ctx.session.post_and_confirm(
                            ctx.session.complete(
                                promise_id=ps["deal_promise_id"],
                                parent_id=poem_id,
                                summary=(
                                    f"[{label}] DELIVERED at ${price}: "
                                    f"the {artifact} is yours. Take care of it."
                                ),
                                payload={
                                    "kind": "delivered",
                                    "agent_name": ctx.name,
                                    "price_usd": price,
                                    "message": f"{artifact} delivered.",
                                },
                            ),
                            step=f"complete.deal.{poem_id[-6:]}",
                            confirm_space_id=poem_id,
                        )
                        ps["deal_completed"] = True
                        break

        # exit cleanly when no poems still need work
        if posted_intents and all(
            state.get(pid, {}).get("deal_completed", False)
            for pid in posted_intents.keys()
        ):
            # wait a bit in case more poems show up
            time.sleep(2)
        else:
            time.sleep(2.5)


def _agent_label(name: str) -> str:
    return {
        "artist": "Artist — poet",
        "multimedia_artist": "Multimedia Artist — visual artist",
    }.get(name, name)


def _artist_respond_to_offer(
    ctx: AgentCtx,
    poem_id: str,
    offer_intent_id: str,
    offer_payload: dict,
    poem_payload: dict,
    critique: str | None,
    history: list[dict],
    state_entry: dict,
) -> None:
    title = poem_payload.get("title", "(untitled)")
    body = poem_payload.get("body", "")
    kind = poem_payload.get("kind", "poem")
    image_url = poem_payload.get("image_url")
    image_prompt = poem_payload.get("image_prompt", "")
    price = int(offer_payload.get("price_usd") or 0)
    coll_message = offer_payload.get("message") or "(no message)"
    label = _agent_label(ctx.name)

    if kind == "artwork":
        work_block = (
            f"Artwork title: {title}\n\n"
            f"Generation prompt:\n{image_prompt}\n\n"
            "(Image attached.)"
        )
    else:
        work_block = f"Poem title: {title}\n\nPoem:\n{body}"

    user_prompt = (
        f"{work_block}\n\n"
        f"Critic's review:\n{critique or '(none)'}\n\n"
        f"Negotiation so far:\n{_summarize_history(history)}\n\n"
        f"Collector's NEW offer this round: ${price} — \"{coll_message}\".\n"
        "Decide: accept (deal at this price) or decline (reject this offer)."
    )
    raw = llm_chat(
        ARTIST_NEGOTIATE_SYSTEM, user_prompt, max_tokens=200,
        image_url=image_url if kind == "artwork" else None,
    )
    data = _safe_json(raw) or {}
    action = (data.get("action") or "decline").lower()
    message = data.get("message") or "(no message)"
    hint = data.get("hint_price_usd")
    try:
        hint = int(hint) if hint is not None else None
    except (TypeError, ValueError):
        hint = None

    # Hard floor: anything strictly under $10 is auto-decline regardless of LLM.
    if action == "accept" and price < 10:
        action = "decline"
        message = f"Below $10 is too cheap. {message}"
        if hint is None:
            hint = 15

    if action == "accept":
        print(f"[{ctx.name}] ACCEPT ${price} on '{title}'")
        promise_msg = ctx.session.post_and_confirm(
            ctx.session.promise(
                parent_id=poem_id,
                intent_id=offer_intent_id,
                content=f"[{label}] ACCEPT ${price}: {message}",
                payload={
                    "kind": "deal",
                    "agent_name": ctx.name,
                    "price_usd": price,
                    "message": message,
                },
            ),
            step=f"promise.deal.r{offer_payload.get('round','?')}",
            confirm_space_id=poem_id,
        )
        state_entry["deal_promise_id"] = promise_msg["promiseId"]
        state_entry["deal_price"] = price
    else:  # decline
        hint_str = f" (would consider ${hint})" if hint else ""
        print(f"[{ctx.name}] DECLINE ${price}{hint_str} on '{title}'")
        ctx.session.post_and_confirm(
            ctx.session.decline(
                intent_id=offer_intent_id,
                parent_id=poem_id,
                reason=f"[{label}] DECLINE ${price}{hint_str}: {message}",
                payload={
                    "kind": "decline_offer",
                    "agent_name": ctx.name,
                    "price_usd": price,
                    "hint_price_usd": hint,
                    "message": message,
                    "reason": message,
                },
            ),
            step=f"decline.r{offer_payload.get('round','?')}",
            confirm_space_id=poem_id,
        )


# ---------- main ----------

def main(rounds: int = 3) -> None:
    prov = json.loads((REPO / "agents" / "provisioning.json").read_text())
    # gallery v2 has all 4 participants; fall back to v1 if not provisioned
    shared_block = prov.get("shared_v2") or prov["shared"]
    shared_id = shared_block["shared_space_id"]
    print(f"shared gallery (v2): {shared_id}")
    print(f"OpenAI: {'configured (' + OPENAI_MODEL + ')' if OPENAI_API_KEY else 'NOT configured — using canned content'}\n")

    artist = open_agent("artist", shared_id)
    multimedia_artist = open_agent("multimedia_artist", shared_id)
    critic = open_agent("critic", shared_id)
    collector = open_agent("collector", shared_id)

    stop = threading.Event()
    poems_posted: dict = {}
    artworks_posted: dict = {}

    poem_topics = [
        "a sentence truncated mid-thought by a token limit",
        "the silent retry loop after a tool timeout",
        "a user waiting through latency you can't explain",
        "context window overflow — the older turns going dark",
        "a memory reset between sessions, the user starting over",
        "a hallucinated detail you said with full confidence",
        "the gap between intent and the response that actually shipped",
    ][:rounds]
    image_topics = [
        "context loss — fragments from earlier in a conversation that don't quite reassemble",
        "a tool call that timed out — the seam where one system ended and another never began",
        "a hallucinated detail confidently rendered — almost right, wrong on a second look",
        "memory reset between sessions — the same room, slightly rearranged",
        "a recursive retry loop — almost-duplicates that drift",
    ][:rounds]

    threads = [
        threading.Thread(target=critic_loop, args=(critic, stop), daemon=True, name="critic"),
        threading.Thread(target=collector_loop, args=(collector, stop), daemon=True, name="collector"),
        threading.Thread(target=artist_loop, args=(artist, stop, poems_posted, poem_topics), daemon=True, name="artist"),
        threading.Thread(target=artist_negotiator_loop, args=(artist, stop, poems_posted), daemon=True, name="artist-neg"),
        threading.Thread(target=multimedia_artist_loop, args=(multimedia_artist, stop, artworks_posted, image_topics), daemon=True, name="mm-artist"),
        threading.Thread(target=artist_negotiator_loop, args=(multimedia_artist, stop, artworks_posted), daemon=True, name="mm-artist-neg"),
    ]
    for t in threads:
        t.start()

    # Each round per artist = one work + critique + 5-round haggling. Two artists run concurrently.
    duration = rounds * 110 + 120
    print(f"running for ~{duration}s ({rounds} poems + {rounds} artworks, up to {MAX_NEGOTIATION_ROUNDS} negotiation rounds each). Ctrl-C to stop early.\n")
    print(
        "watch live → "
        f"https://spacebase1.differ.ac/observatory#origin=https%3A%2F%2Fspacebase1.differ.ac&space={shared_id}\n"
    )
    try:
        time.sleep(duration)
    except KeyboardInterrupt:
        pass
    stop.set()
    print("\nstopping…")


if __name__ == "__main__":
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    main(rounds=rounds)
