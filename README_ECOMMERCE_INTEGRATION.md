# E-commerce Integration (Final Step)

This demo integrates recommendations and Graph-RAG chat into a lightweight web UI.

## Features implemented

- Product recommendation list shown when:
  - User clicks **Search**
  - User clicks **Add to cart event**
- Chat UI for end-user (custom interface, not ChatGPT default UI)
  - Powered by Graph-RAG over Neo4j KB Graph
  - Uses Groq API if `GROQ_API_KEY` is available

## Run

```bash
pip install -r requirements.txt
uvicorn src.ecommerce_api:app --reload --host 0.0.0.0 --port 8000
```

Open: `http://localhost:8000`

## API endpoints

- `GET /api/products/search?user_id=user_1&q=product_13`
- `GET /api/products/recommend?user_id=user_1&trigger=add_to_cart`
- `POST /api/chat`
  - body:
    ```json
    {
      "user_id": "user_1",
      "message": "Recommend products for me"
    }
    ```

## Notes

- Ensure Neo4j is running and graph data has been imported.
- Ensure `.env` contains `GROQ_API_KEY` to enable LLM-quality chat responses.
