import json
import os
from functools import lru_cache

from pymilvus import DataType, MilvusClient


DIMENSIONS = 1024
COLLECTION = "enterprise_rag_obs_bge_m3_documents_auto"
METRIC = "IP"


@lru_cache(maxsize=1)
def client() -> MilvusClient:
    return MilvusClient(uri=os.getenv("MILVUS_URI", "http://127.0.0.1:19530"), timeout=4)


def initialize() -> None:
    db = client()
    if not db.has_collection(COLLECTION):
        schema = db.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, max_length=64, is_primary=True)
        schema.add_field("scope", DataType.VARCHAR, max_length=16)
        schema.add_field("document_url", DataType.VARCHAR, max_length=4096)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DIMENSIONS)
        db.create_collection(COLLECTION, schema=schema, consistency_level="Strong")
    if "vector" not in db.list_indexes(COLLECTION, field_name="vector"):
        indexes = db.prepare_index_params()
        indexes.add_index("vector", index_name="vector", index_type="AUTOINDEX", metric_type=METRIC)
        db.create_index(COLLECTION, indexes)
    db.load_collection(COLLECTION)


def existing_ids(ids: list[str]) -> set[str]:
    rows = set()
    for start in range(0, len(ids), 256):
        records = client().get(COLLECTION, ids[start:start + 256], output_fields=["id"], consistency_level="Strong")
        rows.update(record["id"] for record in records)
    return rows


def write_vectors(records: list[dict]) -> None:
    for start in range(0, len(records), 128):
        client().upsert(COLLECTION, records[start:start + 128])


def search_documents(query: list[float], ids: list[str], limit: int) -> list[str]:
    result = client().search(
        COLLECTION, data=[query], filter=f"id in {json.dumps(ids)}",
        limit=min(limit, len(ids)), search_params={"metric_type": METRIC, "params": {}},
        consistency_level="Strong",
    )
    return [hit["id"] for hit in result[0]]


def delete_vectors(ids: list[str]) -> None:
    if ids:
        client().delete(COLLECTION, ids=ids)
