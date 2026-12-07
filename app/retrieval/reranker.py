import numpy as np
import torch
from sentence_transformers import CrossEncoder

from app.core.config import Settings
from app.models.retrieval import RankedCandidate


class Reranker:
    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

        torch.set_num_threads(settings.model_cpu_threads)

        self.model = CrossEncoder(
            settings.reranker_model_name,
            device=settings.model_device,
            max_length=settings.reranker_max_length,
            cache_folder=str(settings.model_cache_dir),
            trust_remote_code=False,
        )

    def rerank(
        self,
        query: str,
        documents: dict[str, str],
        top_k: int = 5,
    ) -> list[RankedCandidate]:
        if not documents or top_k <= 0:
            return []

        record_ids = list(documents)

        pairs = [(query, documents[record_id]) for record_id in record_ids]

        raw_scores = self.model.predict(
            pairs,
            batch_size=(self.settings.reranker_batch_size),
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),
        )

        scores = np.asarray(
            raw_scores,
            dtype=np.float32,
        ).reshape(-1)

        if len(scores) != len(record_ids):
            raise ValueError("Unexpected reranker output shape")

        if not np.isfinite(scores).all():
            raise ValueError("Non-finite reranker scores")

        results = [
            RankedCandidate(
                record_id=record_id,
                score=float(score),
            )
            for record_id, score in zip(
                record_ids,
                scores,
                strict=True,
            )
        ]

        results.sort(
            key=lambda item: (
                -item.score,
                item.record_id,
            )
        )

        return results[:top_k]
