from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable

try:
    from openai import OpenAI
except Exception:  # pragma: no cover - optional at runtime
    OpenAI = None


USER_ID_PATTERN = re.compile(r"\buser_\d+\b", re.IGNORECASE)
PRODUCT_ID_PATTERN = re.compile(r"\bproduct_\d+\b", re.IGNORECASE)
ACTION_PATTERN = re.compile(r"\b(view|click|add_to_cart)\b", re.IGNORECASE)
load_dotenv()


@dataclass
class RAGConfig:
    neo4j_uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "12345678"))
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"))


class GraphRAGChatbot:
    """RAG chatbot over Neo4j knowledge graph (User-INTERACT->Product)."""

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or RAGConfig()
        self.driver = GraphDatabase.driver(
            self.config.neo4j_uri,
            auth=(self.config.neo4j_user, self.config.neo4j_password),
        )
        self.llm_client = None
        self.llm_model = self.config.groq_model
        if self.config.groq_api_key and OpenAI is not None:
            # Groq supports OpenAI-compatible API.
            self.llm_client = OpenAI(
                api_key=self.config.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
            )

    def close(self) -> None:
        self.driver.close()

    def healthcheck(self) -> None:
        with self.driver.session() as session:
            session.run("RETURN 1").single()

    @staticmethod
    def _extract_entities(question: str) -> dict[str, list[str]]:
        users = [m.group(0).lower() for m in USER_ID_PATTERN.finditer(question)]
        products = [m.group(0).lower() for m in PRODUCT_ID_PATTERN.finditer(question)]
        actions = [m.group(0).lower() for m in ACTION_PATTERN.finditer(question)]
        return {
            "users": sorted(set(users)),
            "products": sorted(set(products)),
            "actions": sorted(set(actions)),
        }

    def _query_global_stats(self) -> dict[str, Any]:
        query = """
        MATCH (u:User)-[r:INTERACT]->(p:Product)
        RETURN
          count(DISTINCT u) AS users,
          count(DISTINCT p) AS products,
          count(r) AS interactions
        """
        with self.driver.session() as session:
            rec = session.run(query).single()
            return dict(rec) if rec else {}

    def _query_top_products(self, limit: int = 5) -> list[dict[str, Any]]:
        query = """
        MATCH (:User)-[r:INTERACT]->(p:Product)
        RETURN p.id AS product_id, count(r) AS interactions
        ORDER BY interactions DESC
        LIMIT $limit
        """
        with self.driver.session() as session:
            return [dict(r) for r in session.run(query, limit=limit)]

    def _query_user_profile(self, user_id: str) -> dict[str, Any]:
        profile_query = """
        MATCH (u:User {id: $user_id})-[r:INTERACT]->(p:Product)
        RETURN
          count(r) AS total_events,
          collect(DISTINCT p.id)[0..10] AS touched_products
        """
        action_query = """
        MATCH (:User {id: $user_id})-[r:INTERACT]->(:Product)
        RETURN r.action AS action, count(*) AS cnt
        ORDER BY cnt DESC
        """
        recent_query = """
        MATCH (:User {id: $user_id})-[r:INTERACT]->(p:Product)
        RETURN p.id AS product_id, r.action AS action, r.timestamp AS ts
        ORDER BY ts DESC
        LIMIT 10
        """
        with self.driver.session() as session:
            profile = session.run(profile_query, user_id=user_id).single()
            actions = [dict(r) for r in session.run(action_query, user_id=user_id)]
            recent = [dict(r) for r in session.run(recent_query, user_id=user_id)]
            return {
                "summary": dict(profile) if profile else {},
                "action_distribution": actions,
                "recent_events": recent,
            }

    def _query_product_profile(self, product_id: str) -> dict[str, Any]:
        profile_query = """
        MATCH (u:User)-[r:INTERACT]->(p:Product {id: $product_id})
        RETURN
          count(r) AS total_events,
          count(DISTINCT u) AS unique_users
        """
        action_query = """
        MATCH (:User)-[r:INTERACT]->(:Product {id: $product_id})
        RETURN r.action AS action, count(*) AS cnt
        ORDER BY cnt DESC
        """
        with self.driver.session() as session:
            profile = session.run(profile_query, product_id=product_id).single()
            actions = [dict(r) for r in session.run(action_query, product_id=product_id)]
            return {
                "summary": dict(profile) if profile else {},
                "action_distribution": actions,
            }

    def _query_similar_products_for_user(self, user_id: str, limit: int = 5) -> list[dict[str, Any]]:
        query = """
        MATCH (:User {id: $user_id})-[:INTERACT]->(seed:Product)<-[:INTERACT]-(other:User)-[:INTERACT]->(cand:Product)
        WHERE NOT EXISTS { MATCH (:User {id: $user_id})-[:INTERACT]->(cand) }
        RETURN cand.id AS product_id, count(*) AS score
        ORDER BY score DESC
        LIMIT $limit
        """
        with self.driver.session() as session:
            return [dict(r) for r in session.run(query, user_id=user_id, limit=limit)]

    def retrieve_context(self, question: str) -> dict[str, Any]:
        entities = self._extract_entities(question)
        context: dict[str, Any] = {
            "question": question,
            "entities": entities,
            "global_stats": self._query_global_stats(),
            "top_products": self._query_top_products(limit=5),
            "user_profiles": {},
            "product_profiles": {},
            "recommendations": {},
        }

        for user_id in entities["users"]:
            context["user_profiles"][user_id] = self._query_user_profile(user_id)
            context["recommendations"][user_id] = self._query_similar_products_for_user(user_id, limit=5)
        for product_id in entities["products"]:
            context["product_profiles"][product_id] = self._query_product_profile(product_id)

        if not entities["users"] and "recommend" in question.lower():
            with self.driver.session() as session:
                top_active = session.run(
                    """
                    MATCH (u:User)-[r:INTERACT]->(:Product)
                    RETURN u.id AS user_id, count(r) AS events
                    ORDER BY events DESC
                    LIMIT 1
                    """
                ).single()
            if top_active:
                uid = top_active["user_id"]
                context["recommendations"][uid] = self._query_similar_products_for_user(uid, limit=5)

        return context

    def _answer_without_llm(self, context: dict[str, Any]) -> str:
        lines: list[str] = []
        stats = context.get("global_stats", {})
        if stats:
            lines.append(
                f"KB Graph currently has {stats.get('users', 0)} users, "
                f"{stats.get('products', 0)} products, and {stats.get('interactions', 0)} interactions."
            )

        for user_id, profile in context.get("user_profiles", {}).items():
            summary = profile.get("summary", {})
            lines.append(f"User {user_id}: {summary.get('total_events', 0)} events.")
            if profile.get("action_distribution"):
                top_action = profile["action_distribution"][0]
                lines.append(f"Most frequent action: {top_action['action']} ({top_action['cnt']}).")
            recs = context.get("recommendations", {}).get(user_id, [])
            if recs:
                rec_text = ", ".join(f"{r['product_id']} (score={r['score']})" for r in recs[:5])
                lines.append(f"Candidate recommendations: {rec_text}.")

        for product_id, profile in context.get("product_profiles", {}).items():
            summary = profile.get("summary", {})
            lines.append(
                f"Product {product_id}: {summary.get('total_events', 0)} events from "
                f"{summary.get('unique_users', 0)} unique users."
            )

        if not lines:
            lines.append("I could not retrieve enough graph evidence for this question.")
        lines.append("Tip: Set GROQ_API_KEY to enable richer natural-language responses.")
        return "\n".join(lines)

    def answer(self, question: str) -> tuple[str, dict[str, Any]]:
        context = self.retrieve_context(question)
        if self.llm_client is None:
            return self._answer_without_llm(context), context

        prompt = (
            "You are an analyst assistant for an e-commerce behavior graph.\n"
            "Answer only from the graph context. If context is missing, say so clearly.\n"
            "Be concise and practical.\n\n"
            f"User question: {question}\n\n"
            f"Graph context JSON:\n{json.dumps(context, ensure_ascii=False, indent=2)}"
        )

        resp = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": "You answer based on graph evidence only."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content or "", context


def run_cli() -> int:
    bot = GraphRAGChatbot()
    try:
        bot.healthcheck()
    except (ServiceUnavailable, AuthError) as exc:
        print("Neo4j connection failed.")
        print(f"Details: {exc}")
        return 1
    except Exception as exc:  # pragma: no cover - defensive
        print(f"Unexpected startup error: {exc}")
        return 1

    print("Graph RAG chatbot is ready. Type 'exit' to quit.")
    print("Examples: 'recommend for user_1', 'summary for product_10', 'global stats'")
    while True:
        question = input("\nYou> ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        answer, _ = bot.answer(question)
        print(f"\nBot> {answer}")

    bot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
