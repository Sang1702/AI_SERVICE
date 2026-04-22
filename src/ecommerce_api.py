from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from neo4j import GraphDatabase
from neo4j.exceptions import AuthError, ServiceUnavailable
from pydantic import BaseModel

from src.graph_rag_chatbot import GraphRAGChatbot


ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
MODEL_META_PATH = ROOT / "outputs" / "models" / "model_best_meta.json"
load_dotenv(ROOT / ".env")

app = FastAPI(title="E-commerce Graph RAG API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class ChatRequest(BaseModel):
    user_id: str
    message: str


def _neo4j_driver():
    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "12345678")
    return GraphDatabase.driver(uri, auth=(user, password))


def _product_payload(product_id: str, score: int | float) -> dict:
    try:
        num = int(product_id.split("_")[1])
    except Exception:
        num = 0
    price = round(10 + (num % 50) * 1.7, 2)
    return {
        "product_id": product_id,
        "title": f"Product {num}",
        "price": price,
        "score": float(score),
    }


def _recommend_for_user(user_id: str, limit: int = 8) -> list[dict]:
    query = """
    MATCH (:User {id: $user_id})-[:INTERACT]->(seed:Product)<-[:INTERACT]-(other:User)-[:INTERACT]->(cand:Product)
    WHERE NOT EXISTS { MATCH (:User {id: $user_id})-[:INTERACT]->(cand) }
    RETURN cand.id AS product_id, count(*) AS score
    ORDER BY score DESC
    LIMIT $limit
    """
    with _neo4j_driver() as driver:
        with driver.session() as session:
            rows = [dict(r) for r in session.run(query, user_id=user_id, limit=limit)]
    return [_product_payload(r["product_id"], r["score"]) for r in rows]


def _top_products(limit: int = 5) -> list[dict]:
    query = """
    MATCH (:User)-[r:INTERACT]->(p:Product)
    RETURN p.id AS product_id, count(r) AS score
    ORDER BY score DESC
    LIMIT $limit
    """
    with _neo4j_driver() as driver:
        with driver.session() as session:
            rows = [dict(r) for r in session.run(query, limit=limit)]
    return [_product_payload(r["product_id"], r["score"]) for r in rows]


def _search_products(keyword: str, user_id: str, limit: int = 8) -> list[dict]:
    keyword = keyword.strip().lower()
    if keyword.startswith("product_"):
        base = [keyword]
    else:
        try:
            n = int(keyword)
            base = [f"product_{n}"]
        except Exception:
            base = []
    recs = _recommend_for_user(user_id=user_id, limit=max(limit, 12))
    if base:
        prioritized = [r for r in recs if r["product_id"] in base]
        others = [r for r in recs if r["product_id"] not in base]
        ordered = prioritized + others
    else:
        ordered = recs
    return ordered[:limit]


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    try:
        with _neo4j_driver() as driver:
            with driver.session() as session:
                session.run("RETURN 1").single()
        return {"status": "ok"}
    except (ServiceUnavailable, AuthError) as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j unavailable: {exc}") from exc


@app.get("/api/dashboard")
def dashboard(user_id: str = Query("user_1")) -> dict:
    stats_query = """
    MATCH (u:User)-[r:INTERACT]->(p:Product)
    RETURN
      count(DISTINCT u) AS users,
      count(DISTINCT p) AS products,
      count(r) AS interactions
    """
    with _neo4j_driver() as driver:
        with driver.session() as session:
            row = session.run(stats_query).single()
            stats = dict(row) if row else {"users": 0, "products": 0, "interactions": 0}

    model_meta = {}
    if MODEL_META_PATH.exists():
        try:
            model_meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
        except Exception:
            model_meta = {}

    return {
        "stats": stats,
        "model_best": model_meta.get("model_best", "unknown"),
        "selection_metric": model_meta.get("selection_metric", "f1_macro"),
        "top_products": _top_products(limit=5),
        "default_recommendations": _recommend_for_user(user_id=user_id, limit=6),
    }


@app.get("/api/products/search")
def search_products(
    user_id: str = Query(..., description="e.g. user_1"),
    q: str = Query("", description="search keyword"),
    limit: int = Query(8, ge=1, le=20),
) -> dict:
    items = _search_products(keyword=q, user_id=user_id, limit=limit)
    return {"trigger": "search", "items": items}


@app.get("/api/products/recommend")
def recommend_products(
    user_id: str = Query(..., description="e.g. user_1"),
    trigger: Literal["search", "add_to_cart"] = Query("search"),
    limit: int = Query(8, ge=1, le=20),
) -> dict:
    items = _recommend_for_user(user_id=user_id, limit=limit)
    return {"trigger": trigger, "items": items}


@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    question = f"{req.message} (current_user={req.user_id})"
    bot = GraphRAGChatbot()
    try:
        bot.healthcheck()
        answer, context = bot.answer(question)
        recs = context.get("recommendations", {}).get(req.user_id, [])
        return {"answer": answer, "recommendations": recs}
    except (ServiceUnavailable, AuthError) as exc:
        raise HTTPException(status_code=503, detail=f"Neo4j unavailable: {exc}") from exc
    finally:
        bot.close()
