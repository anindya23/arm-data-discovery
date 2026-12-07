import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.core.config import Settings


class EmbeddingService:
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        settings: Settings,
    ) -> None:
        self.settings = settings

        torch.set_num_threads(settings.model_cpu_threads)

        settings.model_cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.model = SentenceTransformer(
            settings.embedding_model_name,
            device=settings.model_device,
            cache_folder=str(settings.model_cache_dir),
            trust_remote_code=False,
        )

        self.model.max_seq_length = settings.embedding_max_length

        dimension = self.model.get_sentence_embedding_dimension()

        if dimension != settings.embedding_dimension:
            raise ValueError(
                f"Expected embedding dimension "
                f"{settings.embedding_dimension}, "
                f"received {dimension}"
            )

        if dimension != 384:
            raise ValueError("Database schema requires 384 dimensions")

    def encode_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            batch_size=(self.settings.embedding_batch_size),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 10,
        )

        matrix = np.asarray(
            embeddings,
            dtype=np.float32,
        )

        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite embedding values")

        if matrix.shape != (
            len(texts),
            self.settings.embedding_dimension,
        ):
            raise ValueError(f"Unexpected embedding shape: {matrix.shape}")

        return [[float(value) for value in row] for row in matrix]

    def encode_query(
        self,
        query: str,
    ) -> list[float]:
        text = self.QUERY_PREFIX + query.strip()

        return self.encode_documents([text])[0]
