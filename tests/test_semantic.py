from __future__ import annotations

from memora.config import Settings
from memora.ingest import ingest_text
from memora.redaction import execute_redaction, plan_redaction
from memora.retrieve import retrieve_text
from memora.semantic import (
    embedding_bucket_keys,
    index_episode_embeddings,
    normalize_vector,
)


class FixedEmbedder:
    model_id = "test-fixed-4d-v1"

    def embed(self, texts):
        output = []
        for text in texts:
            lowered = text.casefold()
            if "dog" in lowered or "canine" in lowered or "cat" in lowered:
                output.append((1.0, 0.0, 0.0, 0.0))
            else:
                output.append((0.0, 1.0, 0.0, 0.0))
        return output


def test_vectors_are_normalized_and_lsh_buckets_are_stable():
    vector = normalize_vector((3.0, 4.0, 0.0))
    assert vector == (0.6, 0.8, 0.0)
    assert embedding_bucket_keys(vector, "test-model") == embedding_bucket_keys(vector, "test-model")
    assert len(embedding_bucket_keys(vector, "test-model")) == 8


def test_semantic_retrieval_finds_paraphrase_without_shared_query_terms(database):
    settings = Settings()
    embedder = FixedEmbedder()
    target = ingest_text(database, settings, "Alex adopted a dog from the shelter.").episode_id
    distractor = ingest_text(database, settings, "A submarine crossed the ocean.").episode_id

    index_episode_embeddings(
        database, settings, target, embedder, created_at="2026-12-16T00:00:00Z"
    )
    index_episode_embeddings(
        database, settings, distractor, embedder, created_at="2026-12-16T00:00:00Z"
    )

    result = retrieve_text(
        database,
        settings,
        "Canine companionship",
        query_embedding=embedder.embed(["Canine companionship"])[0],
        embedding_model_id=embedder.model_id,
    )

    assert target in {item.episode_id for item in result.episodes}
    assert distractor not in {item.episode_id for item in result.episodes}
    target_match = next(item for item in result.episodes if item.episode_id == target)
    assert "segments_semantic" in target_match.rank_sources


def test_redaction_cascades_embeddings_and_lsh_buckets(database):
    settings = Settings()
    embedder = FixedEmbedder()
    episode_id = ingest_text(database, settings, "A synthetic dog memory.").episode_id
    index_episode_embeddings(
        database, settings, episode_id, embedder, created_at="2026-12-16T00:00:00Z"
    )
    assert database.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 1
    assert database.execute("SELECT COUNT(*) FROM memory_embedding_buckets").fetchone()[0] == 8

    plan = plan_redaction(
        database, settings, "episode", episode_id, "subject_request", "test_operator"
    )
    execute_redaction(
        database, settings, plan.redaction_id, plan.plan_sha256, "test_approver"
    )

    assert database.execute("SELECT COUNT(*) FROM memory_embeddings").fetchone()[0] == 0
    assert database.execute("SELECT COUNT(*) FROM memory_embedding_buckets").fetchone()[0] == 0


def test_noisy_text_chunks_separate_quotes_and_multiple_topics():
    from memora.semantic import semantic_query_chunks

    text = (
        'No bro I am not gay, he is gay. '
        '"I grab a stick and throw it at the dog." '
        'Hey guys relax. "Gabe Newell is the goat." '
        '"I grab a stick and throw it at Gabe."'
    )
    chunks = semantic_query_chunks(text)
    assert len(chunks) <= 8
    assert any("throw it at the dog" in chunk for chunk in chunks)
    assert any("Gabe Newell is the goat" in chunk for chunk in chunks)
    assert all(1 <= len(chunk) <= 512 for chunk in chunks)


def test_semantic_only_query_allows_punctuation_without_fts_tokens(database):
    settings = Settings()
    embedder = FixedEmbedder()
    target = ingest_text(database, settings, "A dog is sleeping.").episode_id
    index_episode_embeddings(
        database, settings, target, embedder, created_at="2026-12-16T00:00:00Z"
    )
    result = retrieve_text(
        database,
        settings,
        "!!!",
        query_embeddings=[embedder.embed(["canine"])[0]],
        embedding_model_id=embedder.model_id,
    )
    assert target in {item.episode_id for item in result.episodes}


def test_minilm_selects_pinned_x86_and_arm64_artifacts():
    from memora.semantic import (
        MINILM_ARM64_MODEL_ID,
        MINILM_ARM64_ONNX_FILE,
        MINILM_X86_MODEL_ID,
        MINILM_X86_ONNX_FILE,
        _model_artifact_for_arch,
    )

    assert _model_artifact_for_arch("x86_64") == (
        MINILM_X86_ONNX_FILE,
        MINILM_X86_MODEL_ID,
        "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21",
    )
    assert _model_artifact_for_arch("aarch64") == (
        MINILM_ARM64_ONNX_FILE,
        MINILM_ARM64_MODEL_ID,
        "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
    )
