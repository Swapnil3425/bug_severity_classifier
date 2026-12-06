import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

from src.config import API_BASE_URL, DEFAULT_MAX_RECORDS, DEFAULT_PRODUCT, RAW_DIR
from src.utils import ensure_parent, save_json

HEADERS = {
    "Accept": "application/json",
    "User-Agent": "student-research-project/0.1 (bug severity study)",
}


def get_json(url, params=None, timeout=30, retries=3):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        except requests.exceptions.RequestException as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)
                continue
            raise RuntimeError(f"Request failed for {url}: {exc}") from exc

        if response.status_code == 200 and response.text.strip():
            try:
                payload = response.json()
            except ValueError as exc:
                if attempt < retries:
                    time.sleep(2 * attempt)
                    continue
                raise RuntimeError(f"Invalid JSON from {url}: {response.text[:300]}") from exc
            if isinstance(payload, dict) and payload.get("error"):
                raise RuntimeError(f"Bugzilla API error for {url}: {payload.get('message')}")
            return payload

        last_error = RuntimeError(f"HTTP {response.status_code} for {url}: {response.text[:300]}")
        if attempt < retries:
            time.sleep(2 * attempt)
            continue
        raise RuntimeError(str(last_error))

    raise RuntimeError(f"Request to {url} failed after retries: {last_error}")


def fetch_bug_metadata(product=DEFAULT_PRODUCT, max_records=DEFAULT_MAX_RECORDS, batch_size=100):
    rows = []
    offset = 0
    target = max_records
    include_fields = "id,summary,severity,product,component,creation_time,status"
    while len(rows) < target:
        params = {
            "product": product,
            "limit": min(batch_size, target - len(rows)),
            "offset": offset,
            "include_fields": include_fields,
        }
        payload = get_json(f"{API_BASE_URL}/bug", params=params)
        bugs = payload.get("bugs", [])
        if not bugs:
            break
        rows.extend(bugs)
        offset += len(bugs)
        time.sleep(0.2)
    return pd.DataFrame(rows)


def fetch_bug_description(bug_id):
    payload = get_json(f"{API_BASE_URL}/bug/{bug_id}/comment")
    bugs_map = payload.get("bugs", {})
    bug_entry = bugs_map.get(str(bug_id), bugs_map.get(int(bug_id), {}))
    if not isinstance(bug_entry, dict):
        return bug_id, ""

    comments = bug_entry.get("comments", [])
    if not isinstance(comments, list):
        return bug_id, ""

    # Bugzilla stores the original report in the first comment, often with count == 0.
    # Some payloads omit that field, so fall back to the first available text entry.
    candidate_texts = []
    for comment in comments:
        if not isinstance(comment, dict):
            continue
        text = (comment.get("text") or "").strip()
        if comment.get("count") == 0 and text:
            return bug_id, text
        if text:
            candidate_texts.append(text)

    return bug_id, candidate_texts[0] if candidate_texts else ""


def fetch_descriptions_for_bug_ids(bug_ids, workers=8, sleep_seconds=0.05):
    mapping = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_bug_id = {executor.submit(fetch_bug_description, bug_id): bug_id for bug_id in bug_ids}
        for future in as_completed(future_to_bug_id):
            bug_id = future_to_bug_id[future]
            try:
                _, text = future.result()
                mapping[bug_id] = text
            except Exception as exc:  # pragma: no cover - network failure emitted as runtime error
                print(f"WARN: Could not retrieve description for bug {bug_id}: {exc}")
                mapping[bug_id] = ""
            time.sleep(sleep_seconds)
    return mapping


def save_collection_log(query_metadata):
    output_path = RAW_DIR / "collection_log.json"
    save_json(query_metadata, output_path)
    return output_path


def build_raw_dataset(product=DEFAULT_PRODUCT, max_records=DEFAULT_MAX_RECORDS, min_descriptions=500):
    metadata_df = fetch_bug_metadata(product=product, max_records=max_records)
    if metadata_df.empty:
        raise RuntimeError(f"No bug metadata returned for product {product}.")

    metadata_df = metadata_df.rename(columns={"id": "bug_id", "creation_time": "creation_time"})
    bug_ids = list(metadata_df["bug_id"].astype(int).drop_duplicates())
    descriptions = fetch_descriptions_for_bug_ids(bug_ids)
    description_map = {int(key): value for key, value in descriptions.items()}

    raw_df = metadata_df.copy()
    raw_df["description"] = raw_df["bug_id"].map(description_map).fillna("")
    raw_df["summary"] = raw_df["summary"].fillna("").astype(str)
    raw_df["description"] = raw_df["description"].fillna("").astype(str)
    raw_df = raw_df[["bug_id", "summary", "description", "severity", "product", "component", "creation_time", "status"]].copy()
    raw_df["bug_id"] = raw_df["bug_id"].astype(int)
    raw_df["severity"] = raw_df["severity"].astype(str).str.strip().str.lower()

    non_empty_description_count = int(raw_df["description"].fillna("").astype(str).str.strip().ne("").sum())
    if non_empty_description_count < min_descriptions:
        raise RuntimeError(
            f"Insufficient real descriptions: {non_empty_description_count} of {len(raw_df)} rows have non-empty descriptions. "
            "Do not continue with model training until this is fixed."
        )

    output_path = RAW_DIR / "eclipse_bugs.csv"
    ensure_parent(output_path)
    raw_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    save_collection_log(
        {
            "product": product,
            "max_records": int(max_records),
            "retrieved_records": int(len(raw_df)),
            "bug_ids": int(raw_df["bug_id"].nunique()),
            "non_empty_descriptions": non_empty_description_count,
            "retrieval_date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": "Eclipse Bugzilla REST API",
            "query": f"product={product}&limit={max_records}&include_fields=id,summary,severity,product,component,creation_time,status",
        }
    )
    return raw_df
