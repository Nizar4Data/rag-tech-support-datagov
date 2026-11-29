# Data.gov Catalog API & Python SDK Technical Guide (DCAT-US 3.0)

## 1. Authentication and API Keys
All write operations and high-volume read requests to the Data.gov CKAN Action API require a valid `X-Api-Key` HTTP header. Anonymous read requests are limited to 1,000 requests per hour per IP address. Exceeding this quota triggers an `HTTP 429 Too Many Requests` error.

To resolve HTTP 429 errors in Python clients:
- Implement exponential backoff or add a 1-second delay (`time.sleep(1)`) between consecutive requests.
- Include your API key in every request header: `headers={"X-Api-Key": os.environ["DATAGOV_API_KEY"]}`.
- Resolve `HTTP 401 Unauthorized` and `HTTP 403 Forbidden` responses by verifying that the `X-Api-Key` header is present, non-expired, and authorized for the target agency or organization.

## 2. Querying Datasets via Python (CKAN Action API & DCAT-US 3.0)

### 2.1 Retrieving Dataset Metadata (`package_show`)
To retrieve dataset metadata compliant with DCAT-US 3.0, send an HTTP `GET` request to the CKAN Action API endpoint `https://data.gov` with the `id` query parameter (accepting either the dataset UUID or URL slug).

```python
import requests

response = requests.get(
    "https://data.gov",
    params={"id": "consumer-complaint-database"},
    timeout=10,
)
response.raise_for_status()
dataset_metadata = response.json()["result"]
```

A successful `package_show` call returns `{"success": true, "result": {...}}` containing DCAT-US 3.0 aligned fields such as `title`, `notes`, `identifier`, `publisher`, `organization`, `resources`, and `extras`. An `HTTP 404 Not Found` status indicates that the provided `id` does not exist in the Data.gov catalog.

### 2.2 Searching and Paginating Datasets (`package_search`)
To query across multiple datasets in the Data.gov catalog, send an HTTP `GET` request to `https://data.gov` using the `q` query string, `rows` (results per page, maximum 1000), and `start` (zero-based pagination offset) parameters.

```python
import requests

response = requests.get(
    "https://data.gov",
    params={"q": "climate", "rows": 100, "start": 0},
    timeout=10,
)
response.raise_for_status()
search_results = response.json()["result"]["results"]
```

Always paginate large catalog harvests using `start` and `rows` to prevent `HTTP 500 Internal Server Error` or gateway timeouts caused by oversized response payloads.

### 2.3 Connection Timeouts and Robust Error Handling
Standard Python resolution for connection timeouts (`requests.exceptions.Timeout`) and SaaS HTTP errors (`HTTP 400`, `401`, `403`, `404`, `429`, `500`):
- Set an explicit `timeout=10` parameter in `requests.get()`.
- Wrap every API call inside a `try/except requests.exceptions.RequestException` block.
- Call `response.raise_for_status()` so 4xx and 5xx statuses raise `requests.exceptions.HTTPError` cleanly for inspection or retry.
- For `HTTP 400 Bad Request`, validate that all CKAN query parameters (`id`, `q`, `rows`, `start`) are properly URL-encoded and conform to expected types.

## 3. SSL Certificate Verification Errors
If a Python script fails with `SSLCertVerificationError` when connecting to federal endpoints (`catalog.data.gov`), ensure the `certifi` package is updated (`pip install --upgrade certifi`). When running inside corporate or agency networks with custom root certificates, pass `verify=certifi.where()` explicitly to `requests.get()`.

Never disable SSL verification (`verify=False`) in production SaaS environments, as doing so exposes `X-Api-Key` credentials and federal data payloads to man-in-the-middle interception.

## 4. Production Resilience Pattern
For production Python integrations combining authenticated `package_show` metadata lookups, rate-limit protection, strict SSL verification, and timeout safety:
- Reuse a `requests.Session()` configured with `headers={"X-Api-Key": api_key}` and `session.verify = certifi.where()`.
- Enforce `timeout=10` on every `GET` request.
- Wrap calls in `try/except requests.exceptions.RequestException` and apply `time.sleep()` exponential backoff on `HTTP 429` or transient `HTTP 500` errors.
