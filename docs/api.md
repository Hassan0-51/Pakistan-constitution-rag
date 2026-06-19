# API Notes

## Endpoints
- `GET /health` checks whether the service is ready.
- `GET /stats` returns collection metadata.
- `POST /retrieve` fetches relevant chunks.
- `POST /ask` generates a full answer from retrieved context.

## Example request
```json
{
  "question": "What does Article 25 say?",
  "top_k": 5
}
```
