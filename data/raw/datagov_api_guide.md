# Data.gov Catalog API & Python SDK Technical Guide (DCAT-US 3.0)

## 1. Authentication and API Keys
All write operations and high-volume read requests to the Data.gov CKAN Action API require a valid `X-Api-Key` HTTP header. Anonymous read requests are limited to 1,000 requests per hour per IP address. Exceeding this quota triggers an `HTTP 429 Too Many Requests` error.

To resolve HTTP 429 errors in Python clients, implement exponential backoff or add a 1-second delay (`time.sleep(1)`) between consecutive requests.

## 2. Querying Datasets via Python
To retrieve dataset metadata compliant with DCAT-US 3.0, send a `GET` request to `https://data.gov` with the `id` parameter.

Standard Python resolution for connection timeouts (`requests.exceptions.Timeout`):
- Set an explicit `timeout=10` parameter in `requests.get()`.
- Wrap the API call inside a `try/except requests.exceptions.RequestException` block.

## 3. SSL Certificate Verification Errors
If a Python script fails with `SSLCertVerificationError` when connecting to federal endpoints, ensure the `certifi` package is updated (`pip install --upgrade certifi`). Never disable SSL verification (`verify=False`) in production SaaS environments.
