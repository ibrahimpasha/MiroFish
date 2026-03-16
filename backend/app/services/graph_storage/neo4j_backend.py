"""
Neo4j graph storage backend — Community Edition compatible.

Uses the official neo4j Python driver with a single connection-pooled driver
instance.  Vector search is done in-app (CE lacks vector indexes).
"""

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

from neo4j import GraphDatabase

from ...config import Config
from ...utils.logger import get_logger
from .base import GraphStorageBackend
from .embedding_service import EmbeddingService
from .entity_extractor import EntityExtractor

logger = get_logger("graph_storage.neo4j")

# Characters allowed in a Neo4j relationship type identifier
_REL_TYPE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FALLBACK_REL_TYPE = "RELATES_TO"


def _sanitize_rel_type(raw: str) -> str:
    """Convert an ontology edge type string into a safe Neo4j relationship type."""
    candidate = raw.strip().upper().replace(" ", "_").replace("-", "_")
    if _REL_TYPE_RE.match(candidate):
        return candidate
    return _FALLBACK_REL_TYPE


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Neo4jGraphBackend(GraphStorageBackend):
    """Neo4j Community Edition knowledge-graph backend."""

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        embedding_service: Optional[EmbeddingService] = None,
        entity_extractor: Optional[EntityExtractor] = None,
    ):
        self._uri = uri or Config.NEO4J_URI
        self._user = user or Config.NEO4J_USER
        self._password = password or Config.NEO4J_PASSWORD

        self._driver = GraphDatabase.driver(
            self._uri, auth=(self._user, self._password)
        )
        self._embedding = embedding_service or EmbeddingService()
        self._extractor = entity_extractor or EntityExtractor()

        # In-memory episode status tracker
        self._episodes: dict[str, dict] = {}
        self._episode_lock = threading.Lock()

        self._ensure_indexes()
        logger.info("Neo4jGraphBackend connected to %s", self._uri)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self):
        self._driver.close()

    # ------------------------------------------------------------------
    # Index bootstrap
    # ------------------------------------------------------------------

    def _ensure_indexes(self):
        with self._driver.session() as session:
            session.run(
                "CREATE INDEX entity_graph_id IF NOT EXISTS "
                "FOR (n:Entity) ON (n.graph_id)"
            )
            session.run(
                "CREATE INDEX entity_uuid IF NOT EXISTS "
                "FOR (n:Entity) ON (n.uuid)"
            )
            try:
                session.run(
                    "CREATE FULLTEXT INDEX entity_fulltext IF NOT EXISTS "
                    "FOR (n:Entity) ON EACH [n.name, n.summary]"
                )
            except Exception:
                logger.warning("Could not create fulltext index (may already exist)")

    # ------------------------------------------------------------------
    # Graph CRUD
    # ------------------------------------------------------------------

    def create_graph(self, graph_id: str, name: str, description: str) -> dict:
        now = _now_iso()
        with self._driver.session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    "MERGE (g:GraphMeta {graph_id: $gid}) "
                    "SET g.name = $name, g.description = $desc, g.created_at = $now",
                    gid=graph_id, name=name, desc=description, now=now,
                )
            )
        return {"graph_id": graph_id, "name": name, "description": description, "created_at": now}

    def delete_graph(self, graph_id: str) -> None:
        with self._driver.session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    "MATCH (n {graph_id: $gid}) DETACH DELETE n", gid=graph_id
                )
            )
        logger.info("Deleted graph %s", graph_id)

    # ------------------------------------------------------------------
    # Ontology
    # ------------------------------------------------------------------

    def set_ontology(
        self, graph_id: str, entity_types_json: str, edge_types_json: str
    ) -> None:
        with self._driver.session() as session:
            session.execute_write(
                lambda tx: tx.run(
                    "MERGE (o:OntologyDef {graph_id: $gid}) "
                    "SET o.entity_types_json = $et, o.edge_types_json = $ed",
                    gid=graph_id, et=entity_types_json, ed=edge_types_json,
                )
            )

    def _load_ontology(self, graph_id: str) -> tuple[str, str]:
        with self._driver.session() as session:
            rec = session.execute_read(
                lambda tx: tx.run(
                    "MATCH (o:OntologyDef {graph_id: $gid}) "
                    "RETURN o.entity_types_json AS et, o.edge_types_json AS ed",
                    gid=graph_id,
                ).single()
            )
        if rec is None:
            return "[]", "[]"
        return rec["et"], rec["ed"]

    # ------------------------------------------------------------------
    # Episodes
    # ------------------------------------------------------------------

    def add_episodes(self, graph_id: str, episodes: list[dict]) -> list[str]:
        episode_ids: list[str] = []
        for ep in episodes:
            eid = str(uuid.uuid4())
            with self._episode_lock:
                self._episodes[eid] = {
                    "uuid": eid,
                    "graph_id": graph_id,
                    "text": ep.get("data") or ep.get("text", ""),
                    "status": "pending",
                    "created_at": _now_iso(),
                    "error": None,
                }
            episode_ids.append(eid)

        # Launch background processing thread
        t = threading.Thread(
            target=self._process_episodes,
            args=(graph_id, episode_ids),
            daemon=True,
        )
        t.start()
        return episode_ids

    def get_episode_status(self, episode_id: str) -> dict:
        with self._episode_lock:
            ep = self._episodes.get(episode_id)
        if ep is None:
            return {
                "uuid": episode_id,
                "status": "unknown",
                "created_at": None,
                "error": "Episode not found",
            }
        return {
            "uuid": ep["uuid"],
            "status": ep["status"],
            "created_at": ep["created_at"],
            "error": ep["error"],
        }

    def add_text(self, graph_id: str, text: str) -> str:
        ids = self.add_episodes(graph_id, [{"text": text}])
        return ids[0]

    # ------------------------------------------------------------------
    # Background episode processing
    # ------------------------------------------------------------------

    def _process_episodes(self, graph_id: str, episode_ids: list[str]):
        entity_types_json, edge_types_json = self._load_ontology(graph_id)
        ontology_blob = json.dumps(
            {"entity_types": json.loads(entity_types_json),
             "edge_types": json.loads(edge_types_json)}
        )

        for eid in episode_ids:
            with self._episode_lock:
                ep = self._episodes.get(eid)
                if ep is None:
                    continue
                ep["status"] = "processing"
                text = ep["text"]

            try:
                chunks = self._split_text(text, max_chars=100000)
                all_entities: list[dict] = []
                all_rels: list[dict] = []

                for chunk in chunks:
                    result = self._extractor.extract(chunk, ontology_blob)
                    all_entities.extend(result.get("entities", []))
                    all_rels.extend(result.get("relationships", []))

                # Deduplicate entities (name+type)
                seen: dict[tuple[str, str], dict] = {}
                for ent in all_entities:
                    key = (ent["name"].lower(), ent["type"].lower())
                    if key not in seen:
                        seen[key] = ent
                all_entities = list(seen.values())

                # Write to Neo4j
                self._upsert_entities(graph_id, all_entities, eid)
                self._create_relationships(graph_id, all_rels, eid)

                with self._episode_lock:
                    ep["status"] = "processed"

            except Exception as exc:
                logger.exception("Episode %s processing failed", eid)
                with self._episode_lock:
                    ep["status"] = "failed"
                    ep["error"] = str(exc)

    @staticmethod
    def _split_text(text: str, max_chars: int = 3000) -> list[str]:
        """Split text into chunks of at most *max_chars* characters."""
        chunks: list[str] = []
        for i in range(0, len(text), max_chars):
            chunks.append(text[i : i + max_chars])
        return chunks if chunks else [""]

    # ------------------------------------------------------------------
    # Neo4j write helpers
    # ------------------------------------------------------------------

    def _upsert_entities(
        self, graph_id: str, entities: list[dict], episode_id: str
    ):
        now = _now_iso()
        with self._driver.session() as session:
            for ent in entities:
                name = ent["name"]
                etype = ent["type"]
                summary = ent.get("summary", "")
                attrs = json.dumps(ent.get("attributes", {}))

                # Compute embedding (best effort)
                embedding: list[float] = []
                try:
                    embedding = self._embedding.embed(f"{name}. {summary}")
                except Exception:
                    logger.warning("Embedding failed for entity %s", name)

                session.execute_write(
                    lambda tx, n=name, et=etype, s=summary, a=attrs, emb=embedding: tx.run(
                        "MERGE (e:Entity {graph_id: $gid, name: $name, labels: [$etype]}) "
                        "ON CREATE SET e.uuid = $uuid, e.summary = $summary, "
                        "  e.attributes = $attrs, e.embedding = $emb, "
                        "  e.created_at = $now, e.episode_id = $eid "
                        "ON MATCH SET e.summary = $summary, e.attributes = $attrs, "
                        "  e.embedding = CASE WHEN size($emb) > 0 THEN $emb ELSE e.embedding END",
                        gid=graph_id, name=n, etype=et, summary=s,
                        attrs=a, emb=emb, uuid=str(uuid.uuid4()),
                        now=now, eid=episode_id,
                    )
                )

    def _create_relationships(
        self, graph_id: str, relationships: list[dict], episode_id: str
    ):
        now = _now_iso()
        with self._driver.session() as session:
            for rel in relationships:
                source_name = rel["source"]
                target_name = rel["target"]
                rel_type = _sanitize_rel_type(rel["type"])
                fact = rel.get("fact", "")

                # Compute embedding for the fact
                embedding: list[float] = []
                try:
                    if fact:
                        embedding = self._embedding.embed(fact)
                except Exception:
                    logger.warning("Embedding failed for relationship fact")

                # Use APOC-free Cypher: dynamic rel types via separate queries
                # per type (CE has no apoc.create.relationship).
                cypher = (
                    f"MATCH (a:Entity {{graph_id: $gid, name: $src}}) "
                    f"MATCH (b:Entity {{graph_id: $gid, name: $tgt}}) "
                    f"MERGE (a)-[r:`{rel_type}` {{graph_id: $gid}}]->(b) "
                    f"ON CREATE SET r.uuid = $uuid, r.type = $rtype, "
                    f"  r.fact = $fact, r.embedding = $emb, "
                    f"  r.source_node_uuid = a.uuid, r.target_node_uuid = b.uuid, "
                    f"  r.created_at = $now, r.episode_id = $eid "
                    f"ON MATCH SET r.fact = $fact, "
                    f"  r.embedding = CASE WHEN size($emb) > 0 THEN $emb ELSE r.embedding END"
                )
                session.execute_write(
                    lambda tx, c=cypher, sn=source_name, tn=target_name, rt=rel_type, f=fact, emb=embedding: tx.run(
                        c,
                        gid=graph_id, src=sn, tgt=tn, rtype=rt,
                        fact=f, emb=emb, uuid=str(uuid.uuid4()),
                        now=now, eid=episode_id,
                    )
                )

    # ------------------------------------------------------------------
    # Read: nodes & edges
    # ------------------------------------------------------------------

    def get_nodes(
        self, graph_id: str, limit: int = 100, cursor: Optional[str] = None
    ) -> list[dict]:
        cypher = (
            "MATCH (e:Entity {graph_id: $gid}) "
            + ("WHERE e.uuid > $cursor " if cursor else "")
            + "RETURN e ORDER BY e.uuid LIMIT $lim"
        )
        params: dict = {"gid": graph_id, "lim": limit}
        if cursor:
            params["cursor"] = cursor

        with self._driver.session() as session:
            records = session.execute_read(
                lambda tx: list(tx.run(cypher, **params))
            )
        return [self._node_to_dict(r["e"]) for r in records]

    def get_edges(
        self, graph_id: str, limit: int = 100, cursor: Optional[str] = None
    ) -> list[dict]:
        cypher = (
            "MATCH (a:Entity {graph_id: $gid})-[r]->(b:Entity {graph_id: $gid}) "
            + ("WHERE r.uuid > $cursor " if cursor else "")
            + "RETURN r, a, b ORDER BY r.uuid LIMIT $lim"
        )
        params: dict = {"gid": graph_id, "lim": limit}
        if cursor:
            params["cursor"] = cursor

        with self._driver.session() as session:
            records = session.execute_read(
                lambda tx: list(tx.run(cypher, **params))
            )
        return [self._edge_to_dict(r["r"], r["a"], r["b"]) for r in records]

    def get_node(self, node_id: str) -> dict:
        with self._driver.session() as session:
            rec = session.execute_read(
                lambda tx: tx.run(
                    "MATCH (e:Entity {uuid: $uid}) RETURN e", uid=node_id
                ).single()
            )
        if rec is None:
            return {}
        return self._node_to_dict(rec["e"])

    def get_node_edges(self, node_id: str) -> list[dict]:
        with self._driver.session() as session:
            records = session.execute_read(
                lambda tx: list(
                    tx.run(
                        "MATCH (a:Entity {uuid: $uid})-[r]-(b:Entity) "
                        "RETURN r, a, b",
                        uid=node_id,
                    )
                )
            )
        return [self._edge_to_dict(r["r"], r["a"], r["b"]) for r in records]

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(
        self,
        graph_id: str,
        query: str,
        top_k: int = 10,
        scope: str = "both",
    ) -> dict:
        result: dict = {}

        # Try embedding-based search first
        query_vec: Optional[list[float]] = None
        try:
            query_vec = self._embedding.embed(query)
        except Exception:
            logger.warning("Embedding service unavailable, falling back to text search")

        if scope in ("nodes", "both"):
            if query_vec is not None:
                result["nodes"] = self._vector_search_nodes(graph_id, query_vec, top_k)
            else:
                result["nodes"] = self._text_search_nodes(graph_id, query, top_k)

        if scope in ("edges", "both"):
            if query_vec is not None:
                result["edges"] = self._vector_search_edges(graph_id, query_vec, top_k)
            else:
                result["edges"] = self._text_search_edges(graph_id, query, top_k)

        return result

    def _vector_search_nodes(
        self, graph_id: str, query_vec: list[float], top_k: int
    ) -> list[dict]:
        nodes = self.get_nodes(graph_id, limit=5000)
        scored = []
        for n in nodes:
            emb = n.get("embedding")
            if not emb:
                continue
            score = EmbeddingService.cosine_similarity(query_vec, emb)
            scored.append({**n, "score": score})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _vector_search_edges(
        self, graph_id: str, query_vec: list[float], top_k: int
    ) -> list[dict]:
        edges = self.get_edges(graph_id, limit=5000)
        scored = []
        for e in edges:
            emb = e.get("embedding")
            if not emb:
                continue
            score = EmbeddingService.cosine_similarity(query_vec, emb)
            scored.append({**e, "score": score})
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def _text_search_nodes(
        self, graph_id: str, query: str, top_k: int
    ) -> list[dict]:
        """Fallback: full-text or CONTAINS search."""
        try:
            return self._fulltext_search_nodes(graph_id, query, top_k)
        except Exception:
            pass
        # CONTAINS fallback
        with self._driver.session() as session:
            records = session.execute_read(
                lambda tx: list(
                    tx.run(
                        "MATCH (e:Entity {graph_id: $gid}) "
                        "WHERE e.name CONTAINS $q OR e.summary CONTAINS $q "
                        "RETURN e LIMIT $lim",
                        gid=graph_id, q=query, lim=top_k,
                    )
                )
            )
        return [self._node_to_dict(r["e"]) for r in records]

    def _fulltext_search_nodes(
        self, graph_id: str, query: str, top_k: int
    ) -> list[dict]:
        with self._driver.session() as session:
            records = session.execute_read(
                lambda tx: list(
                    tx.run(
                        "CALL db.index.fulltext.queryNodes('entity_fulltext', $q) "
                        "YIELD node, score "
                        "WHERE node.graph_id = $gid "
                        "RETURN node, score ORDER BY score DESC LIMIT $lim",
                        q=query, gid=graph_id, lim=top_k,
                    )
                )
            )
        return [{**self._node_to_dict(r["node"]), "score": r["score"]} for r in records]

    def _text_search_edges(
        self, graph_id: str, query: str, top_k: int
    ) -> list[dict]:
        with self._driver.session() as session:
            records = session.execute_read(
                lambda tx: list(
                    tx.run(
                        "MATCH (a:Entity {graph_id: $gid})-[r]->(b:Entity {graph_id: $gid}) "
                        "WHERE r.fact CONTAINS $q "
                        "RETURN r, a, b LIMIT $lim",
                        gid=graph_id, q=query, lim=top_k,
                    )
                )
            )
        return [self._edge_to_dict(r["r"], r["a"], r["b"]) for r in records]

    # ------------------------------------------------------------------
    # Full graph export
    # ------------------------------------------------------------------

    def get_graph_data(self, graph_id: str) -> dict:
        nodes = self.get_nodes(graph_id, limit=10000)
        edges = self.get_edges(graph_id, limit=10000)

        # Strip embeddings from the export (large and not needed by frontend)
        for n in nodes:
            n.pop("embedding", None)
        for e in edges:
            e.pop("embedding", None)

        return {
            "graph_id": graph_id,
            "nodes": nodes,
            "edges": edges,
            "node_count": len(nodes),
            "edge_count": len(edges),
        }

    # ------------------------------------------------------------------
    # Record → dict helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _node_to_dict(node) -> dict:
        props = dict(node)
        attrs_raw = props.get("attributes", "{}")
        try:
            attributes = json.loads(attrs_raw) if isinstance(attrs_raw, str) else attrs_raw
        except (json.JSONDecodeError, TypeError):
            attributes = {}

        labels = props.get("labels", [])
        if isinstance(labels, str):
            labels = [labels]

        return {
            "uuid": props.get("uuid", ""),
            "name": props.get("name", ""),
            "labels": labels,
            "summary": props.get("summary", ""),
            "attributes": attributes,
            "embedding": props.get("embedding", []),
            "created_at": props.get("created_at", ""),
            "valid_at": props.get("valid_at"),
            "invalid_at": props.get("invalid_at"),
            "expired_at": props.get("expired_at"),
        }

    @staticmethod
    def _edge_to_dict(rel, source_node, target_node) -> dict:
        props = dict(rel)
        return {
            "uuid": props.get("uuid", ""),
            "name": props.get("type", rel.type),
            "fact": props.get("fact", ""),
            "fact_type": props.get("type", rel.type),
            "source_node_uuid": props.get("source_node_uuid", ""),
            "target_node_uuid": props.get("target_node_uuid", ""),
            "source_node_name": dict(source_node).get("name", ""),
            "target_node_name": dict(target_node).get("name", ""),
            "attributes": {},
            "embedding": props.get("embedding", []),
            "created_at": props.get("created_at", ""),
            "valid_at": props.get("valid_at"),
            "invalid_at": props.get("invalid_at"),
            "expired_at": props.get("expired_at"),
            "episodes": [props.get("episode_id")] if props.get("episode_id") else [],
        }
