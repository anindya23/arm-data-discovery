from sqlalchemy import text

from app.db.session import session_scope


def main() -> None:
    queries = {
        "Products": """
            SELECT COUNT(*)
            FROM scientific_products
        """,
        "Scientific files": """
            SELECT COUNT(*)
            FROM scientific_files
        """,
        "Scientific variables": """
            SELECT COUNT(*)
            FROM scientific_variables
        """,
        "Retrieval documents": """
            SELECT COUNT(*)
            FROM retrieval_documents
        """,
        "Verified ARM files": """
            SELECT COUNT(*)
            FROM scientific_files
            WHERE association_verified = TRUE
            AND source_kind = 'arm'
        """,
        "Invalid embedding dimensions": """
            SELECT COUNT(*)
            FROM retrieval_documents
            WHERE vector_dims(embedding) <> 384
        """,
    }

    with session_scope() as session:
        print("\n=== DATABASE INVENTORY ===")

        for label, query in queries.items():
            count: int = session.execute(text(query)).scalar_one()

            print(f"{label}: {count}")

        print("\n=== SAMPLE PRODUCTS ===")

        rows = session.execute(
            text("""
                SELECT product_id, title
                FROM scientific_products
                ORDER BY product_id
                LIMIT 10
            """)
        )

        for row in rows:
            print(row.product_id, "|", row.title)


if __name__ == "__main__":
    main()
