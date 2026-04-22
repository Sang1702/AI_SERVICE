from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pandas as pd
from neo4j.exceptions import AuthError, ServiceUnavailable

from src.neo4j_loader import Neo4jLoader


ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "raw" / "data_user500.csv"


def make_event_id(row_idx: int, user_id: str, product_id: str, action: str, timestamp: str) -> str:
    raw = f"{row_idx}|{user_id}|{product_id}|{action}|{timestamp}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def prepare_rows(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    df = df.sort_values(by=["user_id", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = df["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")

    records: list[dict] = []
    for idx, row in df.iterrows():
        records.append(
            {
                "event_id": make_event_id(
                    row_idx=idx,
                    user_id=str(row["user_id"]),
                    product_id=str(row["product_id"]),
                    action=str(row["action"]),
                    timestamp=str(row["timestamp"]),
                ),
                "user_id": str(row["user_id"]),
                "product_id": str(row["product_id"]),
                "action": str(row["action"]),
                "timestamp": str(row["timestamp"]),
            }
        )
    return records


def main() -> int:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH}")

    uri = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    user = os.getenv("NEO4J_USER", "neo4j")
    password = os.getenv("NEO4J_PASSWORD", "12345678")

    rows = prepare_rows(CSV_PATH)
    loader = Neo4jLoader(uri=uri, user=user, password=password)
    try:
        try:
            loader.create_constraints()
            loader.create_graph(rows, batch_size=1000)
            print(f"Imported {len(rows)} interactions to Neo4j.")
        except ServiceUnavailable as exc:
            print("Cannot connect to Neo4j.")
            print(f"- URI: {uri}")
            print("- Make sure Neo4j is running and Bolt port 7687 is exposed.")
            print("- Docker (PowerShell) example:")
            print(
                "  docker run -d --name neo4j -p 7474:7474 -p 7687:7687 "
                "-e NEO4J_AUTH=neo4j/12345678 neo4j"
            )
            print("- Neo4j Desktop: start DBMS first, then rerun this script.")
            print(f"Details: {exc}")
            return 1
        except AuthError as exc:
            print("Neo4j authentication failed.")
            print("- Check NEO4J_USER / NEO4J_PASSWORD.")
            print("PowerShell example:")
            print('  $env:NEO4J_USER="neo4j"')
            print('  $env:NEO4J_PASSWORD="your_password"')
            print("  python load_to_neo4j.py")
            print(f"Details: {exc}")
            return 1
    finally:
        loader.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
