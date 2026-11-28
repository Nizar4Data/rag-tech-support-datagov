# Data.gov Catalog API & Python SDK Technical Guide (DCAT-US 3.0)

## 1. Authentication and API Keys
All write operations and high-volume read requests to the Data.gov CKAN Action API require a valid `X-Api-Key` HTTP header. Anonymous read requests are limited to 1,000 requests per hour per IP address. Exceeding this quota triggers an `HTTP 429 Too Many Requests` error.

To resolve HTTP 429 errors in Python clients:
- Implement exponential backoff or add a 1-second delay (`time.sleep(1)`) between consecutive requests.
- Include your API key in every request header: `headers={"X-Api-Key": os.environ["DATAGOV_API_KEY"]}`.
- Resolve `HTTP 401 Unauthorized` and `HTTP 403 Forbidden` responses by verifying that the `X-Api-Key` header is present, non-expired, and authorized for the target agency or organization.

## 2. Querying Datasets via Python (CKAN Action API & DCAT-US 3.0)

### 2.1 Retrieving Dataset Metadata (`package_show`)
To retrieve dataset metadata compliant with DCAT-US 3.0, send an HTTP `GET` request to the CKAN Action API endpoint `https://catalog.data.gov/api/3/action/package_show` with the `id` query parameter (accepting either the dataset UUID or URL slug).

```python
import requests

response = requests.get(
    "https://catalog.data.gov/api/3/action/package_show",
    params={"id": "consumer-complaint-database"},
    timeout=10,
)
response.raise_for_status()
dataset_metadata = response.json()["result"]
