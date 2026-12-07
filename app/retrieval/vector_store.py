from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import RetrievalDocument
from app.models.retrieval import RankedCandidate


class VectorStore:
    def search(
        self,
        session: Session,
        query_embedding: list[float],
        embedding_model: str,
        top_k: int = 20,
        eligible_ids: set[str] | None = None,
    ) -> list[RankedCandidate]:
        if len(query_embedding) != 384:
            raise ValueError("Query embedding must have 384 dimensions")

        if top_k <= 0:
            return []

        if eligible_ids is not None and not eligible_ids:
            return []

        distance = RetrievalDocument.embedding.cosine_distance(query_embedding)

        statement = select(
            RetrievalDocument.record_id,
            distance.label("distance"),
        ).where(RetrievalDocument.embedding_model == embedding_model)

        if eligible_ids is not None:
            statement = statement.where(RetrievalDocument.record_id.in_(eligible_ids))

        statement = statement.order_by(
            distance,
            RetrievalDocument.record_id,
        ).limit(top_k)

        rows = session.execute(statement)

        return [
            RankedCandidate(
                record_id=row.record_id,
                score=1.0 - float(row.distance),
            )
            for row in rows
        ]
