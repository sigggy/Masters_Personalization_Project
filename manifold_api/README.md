# Manifold Research API

## Start the server

```bash
pip install -r ../requirements.txt
PYTHONPATH=.. uvicorn manifold_api.main:app --host 127.0.0.1 --port 8000
```

## Sample requests

```bash
curl -H "X-API-Key: research-key-1" \
     http://127.0.0.1:8000/auth-check
```

```python
import requests

BASE_URL = "http://127.0.0.1:8000"
API_KEY = "research-key-1"

# Health check (no auth)
resp = requests.get(f"{BASE_URL}/health")
resp.raise_for_status()
print(resp.json())

# Auth check (requires API key)
resp = requests.get(
    f"{BASE_URL}/auth-check",
    headers={"X-API-Key": API_KEY},
)
resp.raise_for_status()
print(resp.json())
```

Available authenticated endpoints now include:

- `GET /users/{user_id}` – cleaned user metadata
- `GET /users/{user_id}/bets` – optional `start_time`, `end_time`, `limit`
- `GET /users/{user_id}/comments` – comment history (each item includes `contract_id`)
- `GET /users/{user_id}/contracts` – markets created by the user
- `GET /users/strong` – users with >100 bets and >100 created contracts
- `GET /contracts/{contract_id}` – contract metadata
