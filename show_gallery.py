"""Pretty-print the gallery: poems with critiques, the full haggling chain, and outcomes."""
import sys, json
from pathlib import Path
SDK = Path.home() / ".claude" / "skills" / "intent-space-agent-pack" / "sdk"
sys.path.insert(0, str(SDK))
from http_space_tools import HttpSpaceToolSession

REPO = Path(__file__).resolve().parent
prov = json.loads((REPO / "agents" / "provisioning.json").read_text())
# Prefer gallery v2 (with multimedia artist) when available
shared = (prov.get("shared_v2") or prov["shared"])["shared_space_id"]

session = HttpSpaceToolSession(
    endpoint="https://spacebase1.differ.ac",
    workspace=REPO / "agents" / "artist",
    agent_name="artist",
)
session.connect()
ks = json.loads((REPO/"agents/artist/.intent-space/state/known-stations.json").read_text())
target = next(s for s in ks if s["spaceId"] == shared)
session.connect_to(
    endpoint=target["endpoint"], station_token=target["stationToken"],
    audience=target["audience"], sender_id=target["principalId"],
)

top = session.scan_full(shared)
works = [
    m for m in top["messages"]
    if m.get("type") == "INTENT" and (m.get("payload") or {}).get("kind") in ("poem", "artwork")
]

print(f"\n{'='*72}\n  GALLERY — {len(works)} works\n{'='*72}")

for poem in works:
    p = poem["payload"]
    title = p.get("title", "Untitled")
    body = p.get("body", "")
    topic = p.get("topic", "")
    work_kind = p.get("kind", "poem")
    if work_kind == "artwork":
        kind_label = "ARTWORK"
        image_url = p.get("image_url", "")
        local_path = p.get("local_path", "")
        image_prompt = p.get("image_prompt", "")
        print(f"\n\n┌─ {title.upper()} [{kind_label}] ─ topic: {topic}")
        print(f"│  🖼  Image:        {image_url}")
        if local_path:
            print(f"│      saved local: {local_path}")
        for line in (image_prompt[:600] + ("…" if len(image_prompt) > 600 else "")).split("\n"):
            print(f"│  prompt: {line}")
        print("└─")
    else:
        kind_label = "POEM"
        print(f"\n\n┌─ {title.upper()} [{kind_label}] ─ topic: {topic}")
        for line in body.split("\n"):
            print(f"│  {line}")
        print("└─")

    sub = session.scan_full(poem["intentId"])
    deal_price = None
    final_state = None  # "DEAL", "WALK", or None
    promise_ids: dict[str, dict] = {}  # promiseId → metadata

    # First pass: critic critique
    for cm in sub["messages"]:
        cp = cm.get("payload") or {}
        if cm.get("type") == "COMPLETE" and cp.get("role") == "critic":
            score = cp.get("score", "?")
            print(f"\n   📝 CRITIC ({score}/10):")
            for line in (cp.get("critique") or "").split("\n"):
                print(f"      {line}")

    # Second pass: collector's initial buy/pass decision
    for cm in sub["messages"]:
        cp = cm.get("payload") or {}
        if cm.get("type") == "COMPLETE" and cp.get("role") == "collector":
            decision = cp.get("decision", "?").upper()
            print(f"\n   💰 COLLECTOR — initial decision: {decision}")
            for line in (cp.get("reasoning") or "").split("\n"):
                print(f"      {line}")

    # Third pass: walk the negotiation chain in chronological order
    haggling = [
        cm for cm in sub["messages"]
        if (cm.get("payload") or {}).get("kind")
        in ("offer", "decline_offer", "deal", "walk", "delivered")
        or (cm.get("type") == "ACCEPT" and cm.get("promiseId") in promise_ids)
    ]
    # ACCEPTs need the deal-promise IDs first; do a 2-pass collection
    for cm in sub["messages"]:
        cp = cm.get("payload") or {}
        if cm.get("type") == "PROMISE" and cp.get("kind") == "deal":
            promise_ids[cm.get("promiseId")] = cp

    if any(
        (cm.get("payload") or {}).get("kind") in ("offer", "deal", "walk", "delivered")
        for cm in sub["messages"]
    ):
        print("\n   🤝 NEGOTIATION:")

    for cm in sub["messages"]:
        t = cm.get("type")
        cp = cm.get("payload") or {}
        kind = cp.get("kind")
        # Resolve a friendly label per agent
        actor = {
            "artist": "Artist (poet)",
            "multimedia_artist": "Multimedia Artist",
            "collector": "Collector",
            "critic": "Critic",
        }.get(cp.get("agent_name"), cp.get("agent_name", "?"))

        if kind == "offer":
            r = cp.get("round", "?")
            price = cp.get("price_usd")
            msg = cp.get("message", "")
            print(f"      → {actor} OFFER #{r}: ${price}")
            print(f"        \"{msg}\"")
        elif kind == "decline_offer":
            price = cp.get("price_usd")
            hint = cp.get("hint_price_usd")
            hint_str = f" (would consider ${hint})" if hint else ""
            msg = cp.get("message", "")
            print(f"      ← {actor} DECLINE ${price}{hint_str}")
            print(f"        \"{msg}\"")
        elif kind == "walk":
            msg = cp.get("message", "")
            print(f"      ✕ {actor} WALKED")
            print(f"        \"{msg}\"")
            final_state = "WALK"
        elif kind == "deal":
            price = cp.get("price_usd")
            msg = cp.get("message", "")
            print(f"      ✓ {actor} ACCEPTS at ${price}  (PROMISE)")
            print(f"        \"{msg}\"")
            deal_price = price
        elif t == "ACCEPT" and cm.get("promiseId") in promise_ids:
            print(f"        Collector ACCEPTs the deal-promise.")
        elif kind == "delivered":
            price = cp.get("price_usd")
            print(f"      🎁 {actor} DELIVERED at ${price}  (COMPLETE)")
            final_state = "DEAL"

    if final_state == "DEAL":
        print(f"\n   ✅ OUTCOME: SOLD at ${deal_price}")
    elif final_state == "WALK":
        print(f"\n   ❌ OUTCOME: NO DEAL (collector walked)")
    elif any((cm.get("payload") or {}).get("kind") == "offer" for cm in sub["messages"]):
        print(f"\n   ⏳ OUTCOME: still negotiating")
    else:
        print(f"\n   ⊘ OUTCOME: collector passed without offering")
