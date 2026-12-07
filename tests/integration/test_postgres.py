import os

import pytest
from sqlalchemy import text

from app.db.session import session_scope

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_DB_TESTS") != "1",
    reason="Requires running PostgreSQL",
)


def test_database_connection() -> None:
    with session_scope() as session:
        result = session.execute(text("SELECT 1")).scalar_one()

        assert result == 1


def test_vector_extension() -> None:
    with session_scope() as session:
        result = session.execute(
            text("""
                SELECT COUNT(*)
                FROM pg_extension
                WHERE extname = 'vector'
            """)
        ).scalar_one()

        assert result == 1


def test_cosine_distance() -> None:
    with session_scope() as session:
        result = session.execute(
            text("""
                SELECT
                    '[1,0,0]'::vector
                    <=>
                    '[1,0,0]'::vector
            """)
        ).scalar_one()

        assert float(result) == pytest.approx(0.0)
