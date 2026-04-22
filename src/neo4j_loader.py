from __future__ import annotations

from neo4j import GraphDatabase


class Neo4jLoader:
    """Load user behavior events from CSV rows into Neo4j."""

    def __init__(self, uri: str, user: str, password: str) -> None:
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self.driver.close()

    def create_constraints(self) -> None:
        """Create constraints to keep User/Product unique and import idempotent."""
        queries = [
            "CREATE CONSTRAINT user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
            "CREATE CONSTRAINT product_id_unique IF NOT EXISTS FOR (p:Product) REQUIRE p.id IS UNIQUE",
            "CREATE CONSTRAINT interact_event_unique IF NOT EXISTS FOR ()-[r:INTERACT]-() REQUIRE r.event_id IS UNIQUE",
        ]
        with self.driver.session() as session:
            for query in queries:
                session.run(query)

    def clear_graph(self) -> None:
        """Optional utility for resetting the whole graph."""
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")

    def create_graph(self, rows: list[dict], batch_size: int = 1000) -> None:
        """Insert rows in batches using UNWIND (faster than row-by-row transaction)."""
        if not rows:
            return

        query = """
        UNWIND $rows AS row
        MERGE (u:User {id: row.user_id})
        MERGE (p:Product {id: row.product_id})
        MERGE (u)-[r:INTERACT {event_id: row.event_id}]->(p)
        ON CREATE SET
            r.action = row.action,
            r.timestamp = row.timestamp
        """

        with self.driver.session() as session:
            for i in range(0, len(rows), batch_size):
                batch = rows[i : i + batch_size]
                session.execute_write(lambda tx: tx.run(query, rows=batch))
