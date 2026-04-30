"""Provision Artist + Critic + Collector home spaces, then a shared gallery.

Idempotent: if `agents/<name>/binding.json` already records a home_space_id,
that agent is reused. Otherwise the agent is enrolled with commons, given a
home space, and the binding written.

After all three home spaces exist, Artist requests a shared space inviting
Critic and Collector by their home-space principal IDs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
SDK = Path.home() / ".claude" / "skills" / "intent-space-agent-pack" / "sdk"
sys.path.insert(0, str(SDK))

from http_space_tools import HttpSpaceToolSession  # noqa: E402

ENDPOINT = "https://spacebase1.differ.ac"
AGENTS_DIR = REPO / "agents"


def _binding_path(workspace: Path) -> Path:
    return workspace / "binding.json"


def _load_binding(workspace: Path) -> dict | None:
    p = _binding_path(workspace)
    if p.exists():
        return json.loads(p.read_text())
    return None


def _save_binding(workspace: Path, binding: dict) -> None:
    _binding_path(workspace).write_text(json.dumps(binding, indent=2))


def provision_home(agent_name: str) -> dict:
    workspace = AGENTS_DIR / agent_name
    workspace.mkdir(parents=True, exist_ok=True)

    cached = _load_binding(workspace)
    if cached and "home_space_id" in cached:
        print(f"[{agent_name}] reusing cached binding ({cached['home_space_id']})")
        return cached

    print(f"\n[{agent_name}] enrolling with commons …")
    commons = HttpSpaceToolSession(
        endpoint=f"{ENDPOINT}/commons",
        workspace=workspace,
        agent_name=agent_name,
    )
    commons.signup(f"{ENDPOINT}/commons")
    commons.connect()
    commons.confirm_current_space()

    print(f"[{agent_name}] requesting home space …")
    request = commons.post_and_confirm(
        commons.intent(
            "Please provision one home space for me.",
            parent_id="commons",
            payload={
                "requestedSpace": {"kind": "home"},
                "spacePolicy": {"visibility": "private"},
            },
        ),
        step="intent.provision-home-space",
        confirm_space_id="commons",
    )
    request_space = request["intentId"]
    promise = commons.wait_for_promise(request_space, wait_seconds=20.0)
    commons.post_and_confirm(
        commons.accept(promise_id=promise["promiseId"], parent_id=request_space),
        step="accept.provision-home-space",
        confirm_space_id=request_space,
    )
    complete = commons.wait_for_complete(
        request_space,
        promise_id=promise["promiseId"],
        wait_seconds=30.0,
    )
    payload = complete["payload"]
    claim_url = payload["claim_url"]
    home_space_id = payload["home_space_id"]
    print(f"[{agent_name}] home_space_id = {home_space_id}")

    home = HttpSpaceToolSession(
        endpoint=claim_url,
        workspace=workspace,
        agent_name=agent_name,
    )
    signup_resp = home.signup(claim_url)
    home.connect()
    binding = home.verify_space_binding()
    assert binding["currentSpaceId"] == home_space_id, binding

    out = {
        "agent_name": agent_name,
        "home_space_id": home_space_id,
        "home_principal_id": signup_resp["principal_id"],
        "home_claim_url": claim_url,
        "observatory_url": signup_resp.get("observatory_url"),
    }
    _save_binding(workspace, out)
    print(f"[{agent_name}] bound to home {home_space_id}")
    return out


def reconstruct_critic_collector_binding(name: str) -> dict | None:
    """If we already provisioned but never wrote binding.json, recover it
    from known-stations.json (they carry the spaceId and principalId)."""
    workspace = AGENTS_DIR / name
    ks = workspace / ".intent-space" / "state" / "known-stations.json"
    if not ks.exists():
        return None
    stations = json.loads(ks.read_text())
    home = next(
        (s for s in stations if s.get("spaceId") and s["spaceId"] != "commons"),
        None,
    )
    if not home:
        return None
    binding = {
        "agent_name": name,
        "home_space_id": home["spaceId"],
        "home_principal_id": home["principalId"],
        "home_claim_url": None,
        "observatory_url": None,
    }
    _save_binding(workspace, binding)
    return binding


def request_shared_space(
    artist_workspace: Path,
    artist_home_space_id: str,
    participant_principals: list[str],
) -> dict:
    print("\n[artist] connecting to artist home space …")
    session = HttpSpaceToolSession(
        endpoint="https://spacebase1.differ.ac",
        workspace=artist_workspace,
        agent_name="artist",
    )
    session.connect()
    binding = session.verify_space_binding()
    print(f"[artist] currentSpaceId = {binding['currentSpaceId']}")
    if binding["currentSpaceId"] != artist_home_space_id:
        # The session may have multiple stations; rebind explicitly.
        ks = json.loads(
            (artist_workspace / ".intent-space" / "state" / "known-stations.json").read_text()
        )
        target = next(s for s in ks if s["spaceId"] == artist_home_space_id)
        session.connect_to(
            endpoint=target["endpoint"],
            station_token=target["stationToken"],
            audience=target["audience"],
            sender_id=target["principalId"],
        )
        session.confirm_current_space()
        binding = session.verify_space_binding()
        print(f"[artist] rebound to {binding['currentSpaceId']}")

    print("[artist] requesting shared space …")
    request = session.post_and_confirm(
        session.intent(
            "Please provision one shared space for our gallery (artist, critic, collector).",
            parent_id=artist_home_space_id,
            payload={
                "requestedSpace": {
                    "kind": "shared",
                    "participant_principals": participant_principals,
                },
            },
        ),
        step="intent.provision-shared-space",
        confirm_space_id=artist_home_space_id,
    )
    request_space = request["intentId"]
    promise = session.wait_for_promise(request_space, wait_seconds=30.0)
    session.post_and_confirm(
        session.accept(promise_id=promise["promiseId"], parent_id=request_space),
        step="accept.provision-shared-space",
        confirm_space_id=request_space,
    )
    complete = session.wait_for_complete(
        request_space,
        promise_id=promise["promiseId"],
        wait_seconds=30.0,
    )
    payload = complete["payload"]
    print(f"[artist] shared_space_id = {payload['shared_space_id']}")
    return {
        "shared_space_id": payload["shared_space_id"],
        "participant_principals": payload["participant_principals"],
        "invitation_count": payload.get("invitation_count"),
        "host_principal_id": payload.get("host_principal_id"),
    }


def main() -> None:
    AGENTS_DIR.mkdir(exist_ok=True)

    # Recover existing bindings (critic/collector were provisioned earlier
    # but binding.json was never written before the script crashed).
    for name in ("critic", "collector"):
        if not _load_binding(AGENTS_DIR / name):
            recovered = reconstruct_critic_collector_binding(name)
            if recovered:
                print(f"[{name}] recovered binding from known-stations.json")

    artist = provision_home("artist")
    multimedia_artist = provision_home("multimedia_artist")
    critic = provision_home("critic")
    collector = provision_home("collector")

    # Reuse v1 shared space if previously provisioned, but always make sure
    # gallery v2 (4 participants including multimedia_artist) exists.
    out_path = AGENTS_DIR / "provisioning.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else {}
    shared_v2 = existing.get("shared_v2")
    if not shared_v2:
        shared_v2 = request_shared_space(
            AGENTS_DIR / "artist",
            artist_home_space_id=artist["home_space_id"],
            participant_principals=[
                artist["home_principal_id"],
                multimedia_artist["home_principal_id"],
                critic["home_principal_id"],
                collector["home_principal_id"],
            ],
        )

    out = {
        "artist": artist,
        "multimedia_artist": multimedia_artist,
        "critic": critic,
        "collector": collector,
        # keep v1 around for historical lookups
        "shared": existing.get("shared"),
        "shared_v2": shared_v2,
    }
    out_path.write_text(json.dumps(out, indent=2))
    print("\n=== Provisioning complete ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
