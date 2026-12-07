"""Seed a journey with generated questions for the Playwright E2E suite.

Writes directly through JourneyStore (the same code path the generation
funnel uses) so the E2E suite exercises the real reader API and UI
without needing a live LLM. The database path comes from
STUDY_LEARNING_DB_PATH, matching the backend settings the E2E server
runs with; the seeded user is "local-dev", the identity the dev auth
bypass resolves on localhost.

Prints/writes the seeded identifiers as JSON for the spec to read.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.journey_store import JourneyStore

E2E_USER = "local-dev"

QUESTIONS = [
    {
        "question": "Explain how a database index speeds up read queries.",
        "answer": (
            "An index stores a sorted structure (usually a B-tree) over the "
            "indexed columns, so the database can binary-search for matching "
            "rows instead of scanning the whole table.\n\n"
            "```sql\nCREATE INDEX idx_orders_customer ON orders(customer_id);\n"
            "```\n\n"
            "The trade-off is slower writes: every insert or update must also "
            "maintain the index."
        ),
        "difficulty": "medium",
        "learning_objective": "Explain how indexes trade write cost for read speed",
        "source_section": "Storage and indexing",
        "source_quote": "Indexes trade write cost for read speed.",
        "reasoning_summary": "Indexing is the canonical storage trade-off in interviews.",
    },
    {
        "question": "When would you choose a hash index over a B-tree index?",
        "answer": (
            "A hash index answers equality lookups in O(1) and is smaller, but "
            "it cannot serve range scans, sorting, or prefix matches. Choose it "
            "when the access pattern is purely point lookups on a key."
        ),
        "difficulty": "hard",
        "learning_objective": "Compare index structures by access pattern",
        "source_section": "Storage and indexing",
        "source_quote": "Hash indexes only serve equality predicates.",
        "reasoning_summary": "Tests whether the learner matches structures to workloads.",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="Path for the seed JSON output")
    args = parser.parse_args()

    db_path = os.environ.get("STUDY_LEARNING_DB_PATH")
    if not db_path:
        raise SystemExit("STUDY_LEARNING_DB_PATH must point at the E2E database")

    store = JourneyStore(db_path)
    plan = {
        "phases": [
            {
                "title": "Data Systems Foundations",
                "description": "Core storage and retrieval concepts.",
                "modules": [
                    {
                        "title": "Storage Engines",
                        "description": "How databases lay out and find data.",
                        "objectives": [
                            {
                                "title": "Explain index structures",
                                "kind": "concept",
                                "source_section": "Storage and indexing",
                            },
                            {
                                "title": "Choose indexes for a workload",
                                "kind": "scenario",
                                "source_section": "Storage and indexing",
                            },
                        ],
                    }
                ],
            }
        ]
    }
    journey = store.create_journey(
        user_id=E2E_USER,
        title="E2E Backend Journey",
        goal="Validate the study reader end to end",
        source_type="static_topic",
        source_topic_id="backend",
        track="backend",
        level="mid",
        plan=plan,
        provenance={"seeded_by": "seed_e2e_journey.py"},
    )
    batch, created = store.create_batch(
        user_id=E2E_USER,
        journey_id=journey["id"],
        idempotency_key="e2e-batch-1",
        slot_count=len(QUESTIONS),
    )
    if not created:
        raise SystemExit("e2e-batch-1 already exists; remove the database and reseed")

    slots = store.get_batch_slots(
        user_id=E2E_USER, journey_id=journey["id"], batch_id=batch["id"]
    )
    for slot, payload in zip(slots, QUESTIONS):
        store.accept_slot(
            user_id=E2E_USER,
            journey_id=journey["id"],
            slot_id=slot["id"],
            question_ref=f"e2e-{slot['id'][:8]}",
            question_json=json.dumps(payload),
            question_text=payload["question"],
            fingerprint=f"e2e-fp-{slot['id']}",
            signature=["index", "storage"],
            embedding=None,
        )

    seed = {
        "journey_id": journey["id"],
        "batch_id": batch["id"],
        "slot_ids": [slot["id"] for slot in slots],
        "questions": QUESTIONS,
    }
    Path(args.out).write_text(json.dumps(seed, indent=2) + "\n", encoding="utf-8")
    print(f"seeded journey {journey['id']} with {len(slots)} questions -> {args.out}")


if __name__ == "__main__":
    main()
