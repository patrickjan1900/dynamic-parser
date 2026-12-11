"""MongoDB persistence: the JSON file and the MongoDB document are the SAME document.

Old behaviour: the file was written from one object, then storage.py cleaned a *copy*
again, rewrote `document`, added `_id` / `document_id` and merged it with `$set`
(which keeps stale fields from earlier runs). So the file and MongoDB could differ.

Now:
1. `finalize_final_response` builds the one canonical document (with `_id` and
   `document_id`). Nothing downstream changes it.
2. The JSON file is written from that document.
3. `save_final_response` stores exactly that document with a full replace
   (no `$set` merge), reads it back and checks it equals the file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_INT64 = 2 ** 63


class MongoMismatchError(RuntimeError):
    """The document read back from MongoDB differs from the one that was written."""


def make_document_id(source_file: str, entity_name: str) -> str:
    """Stable ID for the same source file and entity (unchanged from before)."""
    identity = f"{source_file.strip().casefold()}::{entity_name.strip().casefold()}"
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def canonicalize(value: Any) -> Any:
    """Plain JSON types only (what the file holds and what MongoDB can store)."""
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def assert_bson_safe(value: Any, path: str = "$") -> None:
    """Fail before writing if MongoDB would reject or silently alter the document."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or "\x00" in key:
                raise ValueError(f"Invalid MongoDB field name at {path}: {key!r}")
            assert_bson_safe(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_bson_safe(item, f"{path}[{index}]")
    elif isinstance(value, int) and not isinstance(value, bool):
        if not -_INT64 <= value < _INT64:
            raise ValueError(f"Integer too large for MongoDB at {path}")
    elif isinstance(value, str) and "\x00" in value:
        raise ValueError(f"NUL character in string at {path}")


def finalize_final_response(report: dict[str, Any]) -> dict[str, Any]:
    """The single document that is written to the JSON file AND to MongoDB."""
    if not isinstance(report, dict):
        raise TypeError("Final response must be a dictionary.")

    document = canonicalize(report)
    meta = document.get("document")
    entity = document.get("entity")
    if not isinstance(meta, dict) or not isinstance(entity, dict):
        raise ValueError("Final response needs 'document' and 'entity' objects.")

    source_file = str(meta.get("source_file") or "").strip()
    entity_name = str(meta.get("entity_name") or entity.get("name") or "").strip()
    if not source_file:
        raise ValueError("Final response is missing document.source_file.")
    if not entity_name:
        raise ValueError("Final response is missing the entity name.")

    document_id = make_document_id(source_file, entity_name)
    body = {k: v for k, v in document.items() if k not in ("_id", "document_id")}
    final = {"_id": document_id, "document_id": document_id, **body}
    assert_bson_safe(final)
    return final


def diff_documents(expected: Any, actual: Any, path: str = "$") -> list[str]:
    """Paths where two documents differ (order of object keys is ignored)."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        out: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            if key not in actual:
                out.append(f"{path}.{key}: missing in MongoDB")
            elif key not in expected:
                out.append(f"{path}.{key}: extra in MongoDB")
            else:
                out += diff_documents(expected[key], actual[key], f"{path}.{key}")
        return out
    if isinstance(expected, list) and isinstance(actual, list):
        out = [f"{path}: length {len(expected)} != {len(actual)}"] if len(expected) != len(actual) else []
        for index, (a, b) in enumerate(zip(expected, actual)):
            out += diff_documents(a, b, f"{path}[{index}]")
        return out
    return [] if expected == actual else [f"{path}: value differs"]


def _collection(mongo_config: Any, client: Any):
    if not getattr(mongo_config, "database", None):
        raise ValueError("MongoDB database name is missing.")
    if not getattr(mongo_config, "collection", None):
        raise ValueError("MongoDB collection name is missing.")
    return client[mongo_config.database][mongo_config.collection]


def _open_client(mongo_config: Any, client: Any | None):
    """Returns (client, must_close)."""
    if client is not None:
        return client, False
    if not getattr(mongo_config, "uri", None):
        raise ValueError("MongoDB URI is missing. Set MONGODB_URI in your .env file.")
    try:
        from pymongo import MongoClient
    except ImportError as exc:
        raise RuntimeError(
            "MongoDB storage requires PyMongo. Install it using: pip install pymongo"
        ) from exc
    opened = MongoClient(mongo_config.uri, serverSelectionTimeoutMS=5000)
    opened.admin.command("ping")          # fail early if MongoDB is not reachable
    return opened, True


def save_final_response(
    document: dict[str, Any], mongo_config: Any, client: Any | None = None
) -> dict[str, Any]:
    """Store `document` exactly as given (replace, not merge) and verify it."""
    if not getattr(mongo_config, "enabled", False):
        return {"status": "skipped", "reason": "MongoDB is disabled in config."}

    document_id = document.get("_id")
    if not document_id or document.get("document_id") != document_id:
        raise ValueError("Pass the result of finalize_final_response().")
    assert_bson_safe(document)

    mongo_client, must_close = _open_client(mongo_config, client)
    try:
        collection = _collection(mongo_config, mongo_client)
        collection.replace_one({"_id": document_id}, document, upsert=True)

        result: dict[str, Any] = {
            "status": "saved",
            "document_id": document_id,
            "database": mongo_config.database,
            "collection": mongo_config.collection,
            "operation": "replace",
        }
        if getattr(mongo_config, "verify_after_save", True):
            stored = collection.find_one({"_id": document_id})
            problems = diff_documents(canonicalize(document), canonicalize(stored or {}))
            if problems:
                raise MongoMismatchError(
                    "MongoDB document differs from the final response: "
                    + "; ".join(problems[:5])
                )
            result["verified"] = True
        return result
    finally:
        if must_close:
            mongo_client.close()


def verify_json_file(
    json_path: str | Path, mongo_config: Any, client: Any | None = None
) -> dict[str, Any]:
    """Compare a saved *_final_response.json with the document stored in MongoDB."""
    document = json.loads(Path(json_path).read_text(encoding="utf-8"))
    document_id = document.get("_id")
    if not document_id:
        raise ValueError("The JSON file has no _id (it was not written by this pipeline version).")

    mongo_client, must_close = _open_client(mongo_config, client)
    try:
        stored = _collection(mongo_config, mongo_client).find_one({"_id": document_id})
    finally:
        if must_close:
            mongo_client.close()

    if stored is None:
        return {"document_id": document_id, "identical": False,
                "differences": ["document not found in MongoDB"]}
    problems = diff_documents(canonicalize(document), canonicalize(stored))
    return {"document_id": document_id, "identical": not problems, "differences": problems}
