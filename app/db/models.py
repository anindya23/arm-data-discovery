from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    ForeignKey,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class ScientificProduct(Base):
    __tablename__ = "scientific_products"

    record_id: Mapped[str] = mapped_column(
        String(100),
        primary_key=True,
    )

    product_id: Mapped[str | None] = mapped_column(
        String(255),
        index=True,
    )

    title: Mapped[str] = mapped_column(Text)

    description: Mapped[str] = mapped_column(
        Text,
        default="",
    )

    sites: Mapped[list[str]] = mapped_column(
        ARRAY(String),
        default=list,
    )

    keywords: Mapped[list[str]] = mapped_column(
        ARRAY(String),
        default=list,
    )

    record_type: Mapped[str] = mapped_column(
        String(30),
        index=True,
    )

    instrument: Mapped[str | None] = mapped_column(
        Text,
    )

    metadata_payload: Mapped[dict[str, Any]] = mapped_column(JSONB)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )


class ScientificVariableRow(Base):
    __tablename__ = "scientific_variables"

    id: Mapped[int] = mapped_column(
        primary_key=True,
        autoincrement=True,
    )

    record_id: Mapped[str] = mapped_column(
        ForeignKey(
            "scientific_products.record_id",
            ondelete="CASCADE",
        ),
        index=True,
    )

    name: Mapped[str] = mapped_column(
        String(255),
        index=True,
    )

    standard_name: Mapped[str | None] = mapped_column(
        String(255),
        index=True,
    )

    units: Mapped[str | None] = mapped_column(
        String(100),
    )

    description: Mapped[str | None] = mapped_column(
        Text,
    )

    evidence: Mapped[str] = mapped_column(
        String(30),
    )


class ScientificFileRow(Base):
    __tablename__ = "scientific_files"

    file_id: Mapped[str] = mapped_column(
        String(100),
        primary_key=True,
    )

    filename: Mapped[str] = mapped_column(Text)

    product_id: Mapped[str | None] = mapped_column(
        String(255),
        index=True,
    )

    association_verified: Mapped[bool] = mapped_column(
        default=False,
    )

    source_kind: Mapped[str] = mapped_column(
        String(30),
    )

    file_payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB,
    )


class RetrievalDocument(Base):
    __tablename__ = "retrieval_documents"

    record_id: Mapped[str] = mapped_column(
        ForeignKey(
            "scientific_products.record_id",
            ondelete="CASCADE",
        ),
        primary_key=True,
    )

    document_text: Mapped[str] = mapped_column(Text)

    document_sha256: Mapped[str] = mapped_column(
        String(64),
    )

    embedding: Mapped[Any] = mapped_column(
        Vector(384),
        nullable=False,
    )

    embedding_model: Mapped[str] = mapped_column(
        String(255),
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
