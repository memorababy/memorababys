from __future__ import annotations

from memora.bc import bc_text
from memora.config import Settings
from memora.ingest import ingest_text
from memora.semantic import index_episode_embeddings


class FixedEmbedder:
    model_id = "test-fixed-4d-v1"

    def embed(self, texts):
        output = []
        for text in texts:
            lowered = text.casefold()
            if "dog" in lowered or "canine" in lowered or "puppy" in lowered:
                output.append((1.0, 0.0, 0.0, 0.0))
            else:
                output.append((0.0, 1.0, 0.0, 0.0))
        return output


def test_bc_retrieves_related_memory_and_stores_messy_paragraph(database):
    settings = Settings()
    embedder = FixedEmbedder()
    old_episode = ingest_text(
        database, settings, "Alex adopted a dog last year."
    ).episode_id

    index_episode_embeddings(
        database, settings, old_episode, embedder, created_at="2026-12-16T00:00:00Z"
    )

    messy = (
        'No bro, I am not gay, he is gay. '
        '"I grabbed a stick and threw it near the canine." '
        'Hey guys relax. "Gabe Newell is the goat." '
        '"I grabbed a stick and threw it at Gabe."'
    )
    result = bc_text(
        database,
        settings,
        messy,
        embedder=embedder,
        store_input=True,
        limit=10,
        max_hops=2,
    )

    assert result.operation == "bc"
    assert result.stored is True
    assert result.episode_id is not None
    assert result.episode_id != old_episode
    assert result.semantic_enabled is True
    related_episode_ids = {
        item["memory_id"] for item in result.related
        if item["memory_type"] == "episode"
    }
    assert old_episode in related_episode_ids
    # BC searches the post-ingest state, so the current episode is eligible too.
    assert result.episode_id in related_episode_ids
    assert result.related[0]["rank"] == 1
    assert result.elapsed_ms >= 0
    assert database.execute(
        "SELECT COUNT(*) FROM episodes WHERE content = ?", (messy,)
    ).fetchone()[0] == 1


def test_bc_can_retrieve_without_persisting(database):
    result = bc_text(
        database,
        Settings(),
        "A paragraph to look up, not to store.",
        store_input=False,
    )
    assert result.stored is False
    assert result.episode_id is None


def test_bc_survives_optional_embedding_failure(database):
    class BrokenEmbedder:
        model_id = "broken"

        def embed(self, texts):
            raise RuntimeError("model temporarily unavailable")

    result = bc_text(
        database,
        Settings(),
        "A messy paragraph must still be stored.",
        embedder=BrokenEmbedder(),
        store_input=True,
    )
    assert result.stored is True
    assert result.semantic_enabled is False
    assert result.semantic_index_status == "failed_rebuildable"



def test_bc_retrieves_the_new_episode_after_ingest(database):
    result = bc_text(
        database,
        Settings(),
        "A new synthetic memory says Alex likes astronomy.",
        store_input=True,
    )

    assert result.episode_id is not None
    assert result.stored is True
    assert any(
        item["memory_type"] == "episode" and item["memory_id"] == result.episode_id
        for item in result.related
    )
