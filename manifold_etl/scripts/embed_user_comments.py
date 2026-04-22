"""Embed comment text for strong users via the internal API."""

from __future__ import annotations

import argparse
import logging

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from .. import config
from manifold_common.models import CommentEmbeddingPayload
from ._embedding_api import (
    EmbeddingAPISettings,
    EmbeddingsAPIClient,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate embeddings for user comments via the internal API.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging level (DEBUG, INFO, WARNING, ...).",
    )
    return parser.parse_args()


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def embed_comments(
    client: EmbeddingsAPIClient,
    model: SentenceTransformer,
    *,
    batch_size: int,
    model_name: str,
    model_version: str,
) -> None:
    logger.info(
        "Scanning for staged user comments that require embeddings (fetching up to %s per batch)...",
        batch_size,
    )

    progress = tqdm(desc="Embedding comments", unit="comment")
    total_embedded = 0

    while True:
        pending = client.get_pending_stage_comments(limit=batch_size)
        if not pending:
            break

        texts = [comment.text or "" for comment in pending]
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        payloads = [
            CommentEmbeddingPayload(
                comment_id=comment.comment_id,
                embedding=vector.tolist(),
            )
            for comment, vector in zip(pending, vectors)
        ]

        response = client.upsert_stage_comment_embeddings(payloads)
        progress.update(len(pending))
        total_embedded += response.upserted

    progress.close()

    if total_embedded == 0:
        logger.info("No comments require embeddings; nothing to do.")
    else:
        logger.info(
            "Embeddings updated successfully for %s comments using %s (version=%s).",
            total_embedded,
            model_name,
            model_version,
        )


def run() -> None:
    args = parse_args()
    configure_logging(args.log_level)

    try:
        api_settings = EmbeddingAPISettings.from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    model_name = config.EMBEDDING_MODEL_NAME
    model_version = config.EMBEDDING_MODEL_VERSION
    batch_size = config.EMBEDDING_BATCH_SIZE
    device = config.EMBEDDING_DEVICE

    logger.info("Loading embedding model %s", model_name)
    if device:
        model = SentenceTransformer(model_name, device=device)
    else:
        model = SentenceTransformer(model_name)

    max_seq_length = config.EMBEDDING_MAX_SEQ_LENGTH
    if max_seq_length:
        logger.info("Setting max sequence length to %s tokens", max_seq_length)
        model.max_seq_length = max_seq_length

    with EmbeddingsAPIClient(
        base_url=api_settings.base_url,
        api_key=api_settings.api_key,
        api_key_header=api_settings.api_key_header,
        timeout=api_settings.timeout,
        verify=api_settings.verify,
    ) as client:
        embed_comments(
            client=client,
            model=model,
            batch_size=batch_size,
            model_name=model_name,
            model_version=model_version,
        )


if __name__ == "__main__":
    run()
