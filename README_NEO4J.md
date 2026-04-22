# Neo4j KB Graph from `data_user500.csv`

## Graph design

- Nodes:
  - `(:User {id})`
  - `(:Product {id})`
- Relationship:
  - `(:User)-[:INTERACT {event_id, action, timestamp}]->(:Product)`

`event_id` is deterministic from each CSV row, so importing multiple times does not duplicate events.

## Setup

1. Start Neo4j (Desktop or Docker):

```bash
docker run -d --name neo4j -p7474:7474 -p7687:7687 -e NEO4J_AUTH=neo4j/12345678 neo4j
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Import CSV into Neo4j:

```bash
python load_to_neo4j.py
```

## Optional env vars

- `NEO4J_URI` (default: `bolt://localhost:7687`)
- `NEO4J_USER` (default: `neo4j`)
- `NEO4J_PASSWORD` (default: `12345678`)

## Useful queries

See `queries/neo4j_queries.cypher`.
