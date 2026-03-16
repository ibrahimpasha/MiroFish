# Replace Zep Cloud with Local Neo4j — Design Spec

**Date:** 2026-03-14
**Status:** Approved
**Scope:** MiroFish backend — replace all Zep Cloud dependencies with local Neo4j + LLM-based entity extraction + local embeddings for semantic search.

---

## Problem

MiroFish uses Zep Cloud for knowledge graph storage, entity extraction, and semantic search. The free tier hit its episode usage limit during a stock intelligence graph build (346/356 batches). A local Neo4j instance eliminates cloud rate limits, costs, and external dependencies.

## Decision

**Approach A: Abstraction Layer.** Build a `GraphStorageBackend` interface mirroring the 11 unique Zep API methods. Implement `Neo4jGraphBackend`. Update services and their consumers to use the abstraction. Zero frontend changes.

## Constraints

- LLM: Qwen 3.5-9B on LM Studio at `http://192.168.0.134:1234` (32K context)
- Embeddings: `text-embedding-nomic-embed-text-v1.5` on the same LM Studio instance
- Neo4j: Docker container, **Enterprise Edition 5.x** (evaluation license, required for vector indexes)
- Must preserve the async episode processing pattern (frontend polls for status)
- Must preserve all REST API response shapes (zero frontend changes)
- Existing Zep data is discarded — fresh start with Neo4j (no data migration)

---

## Architecture

### New Files

```
backend/app/services/graph_storage/
├── __init__.py
├── base.py              # GraphStorageBackend abstract interface
├── neo4j_backend.py     # Neo4j implementation
├── entity_extractor.py  # LLM-based text → nodes/edges
└── embedding_service.py # nomic-embed-text for semantic search
```

### Interface (`base.py`)

Abstract base class `GraphStorageBackend` with these methods:

| Method | Replaces Zep Call | Purpose |
|--------|-------------------|---------|
| `create_graph(id, name, desc)` | `graph.create()` | Create a graph namespace |
| `delete_graph(id)` | `graph.delete()` | Delete graph and all its data |
| `set_ontology(graph_id, entities, edges)` | `graph.set_ontology()` | Define node labels and edge types |
| `add_episodes(graph_id, episodes) → list[str]` | `graph.add_batch()` | Async ingest text; returns episode UUIDs for polling |
| `get_episode_status(episode_id)` | `graph.episode.get()` | Poll processing status |
| `get_nodes(graph_id, limit, cursor)` | `graph.node.get_by_graph_id()` | Paginated node retrieval |
| `get_edges(graph_id, limit, cursor)` | `graph.edge.get_by_graph_id()` | Paginated edge retrieval |
| `get_node(node_id)` | `graph.node.get()` | Single node lookup |
| `get_node_edges(node_id)` | `graph.node.get_entity_edges()` | Edges connected to a node |
| `search(graph_id, query, top_k, scope)` | `graph.search()` | Semantic fact search; `scope`: `"nodes"`, `"edges"`, or `"both"` (default) |
| `add_text(graph_id, text)` | `graph.add()` | Single text ingestion |
| `get_graph_data(graph_id)` | Combined nodes+edges fetch | Returns full graph dict with nodes, edges, and temporal fields |

### Neo4j Data Model

Each graph is isolated by a `graph_id` property on all nodes and edges.

**Nodes:**
```cypher
(:Entity {
  uuid: string,
  graph_id: string,
  name: string,
  summary: string,
  labels: [string],
  attributes: map,
  embedding: [float],
  created_at: datetime,
  valid_at: datetime,
  invalid_at: datetime,
  expired_at: datetime
})
```

**Edges — use typed Neo4j relationships from the ontology:**
```cypher
(a:Entity)-[:COMPETES_WITH {
  uuid: string,
  graph_id: string,
  type: string,          -- preserved for API compatibility
  fact: string,
  source_node_uuid: string,
  target_node_uuid: string,
  embedding: [float],
  created_at: datetime,
  valid_at: datetime,
  invalid_at: datetime,
  expired_at: datetime
}]->(b:Entity)
```

Relationship types are dynamically created from the ontology's `edge_types` (e.g., `COMPETES_WITH`, `WORKS_FOR`). The `type` string property is kept for API response compatibility. `source_node_uuid` and `target_node_uuid` are stored as explicit properties so `get_edges()` can return them without resolving endpoints on every query.

**Ontology metadata:**
```cypher
(:OntologyDef {
  graph_id: string,
  entity_types_json: string,
  edge_types_json: string
})
```

**Graph metadata:**
```cypher
(:GraphMeta {
  graph_id: string,
  name: string,
  description: string,
  created_at: datetime
})
```

### Indexes

Created once globally (not per-graph, with `graph_id` post-filter):

```cypher
-- Vector index for semantic search (768-dim nomic embeddings)
CREATE VECTOR INDEX entity_embeddings
FOR (n:Entity) ON (n.embedding)
OPTIONS {indexConfig: {`vector.dimensions`: 768, `vector.similarity_function`: 'cosine'}}

-- Full-text fallback index
CREATE FULLTEXT INDEX entity_text
FOR (n:Entity) ON EACH [n.name, n.summary]

-- Lookup indexes
CREATE INDEX entity_graph_id FOR (n:Entity) ON (n.graph_id)
CREATE INDEX entity_uuid FOR (n:Entity) ON (n.uuid)
```

### Neo4j Driver Lifecycle

`Neo4jGraphBackend.__init__()` creates a single `neo4j.GraphDatabase.driver()` instance with a connection pool (default pool size). The driver is shared across all requests. Sessions are created per-operation using `driver.session()` context managers. Write operations use explicit write transactions (`session.execute_write()`), reads use `session.execute_read()`. The driver is closed on application shutdown via a Flask `atexit` handler.

---

## Entity Extraction Pipeline (`entity_extractor.py`)

Replaces Zep's automatic text-to-graph processing.

### Flow

1. `add_episodes()` queues text episodes in a `processing_queue` dict with status `pending`. Returns a list of generated episode UUIDs.
2. A background thread picks up episodes and for each text chunk:
   - Loads the graph's ontology from Neo4j (`OntologyDef` node)
   - Splits text into **3K-char chunks** (small enough for reliable structured extraction from a 9B model)
   - Sends each chunk + ontology to Qwen via `LLMClient.chat_json()`
   - Extraction prompt asks Qwen to return:
     ```json
     {
       "entities": [
         {"name": "Apple Inc", "type": "Company", "attributes": {"org_name": "Apple"}}
       ],
       "relationships": [
         {"source": "Apple Inc", "type": "COMPETES_WITH", "target": "Google",
          "fact": "Apple competes with Google in AI services"}
       ]
     }
     ```
   - **JSON schema validation** of each extraction result before storing (verify required fields, valid types from ontology). Retry once on malformed JSON.
3. **Deduplication** via Cypher MERGE on `(name, type, graph_id)`.
4. **Embedding** generated for each new entity/relationship via `EmbeddingService`.
5. **Status tracking**: `pending` → `processing` → `processed` (or `failed` with error detail).

### Episode Status Object

Returned by `get_episode_status()`, matches the shape the frontend expects:

```python
{
    "uuid": "episode_id",
    "status": "processed",  # pending | processing | processed | failed
    "created_at": "2026-03-14T...",
    "error": None  # or error message if failed
}
```

---

## Semantic Search & Embedding (`embedding_service.py`)

### Embedding Generation

Calls LM Studio's OpenAI-compatible embedding endpoint:

```
POST http://192.168.0.134:1234/v1/embeddings
{"model": "text-embedding-nomic-embed-text-v1.5", "input": "text"}
→ 768-dim float vector
```

### What Gets Embedded

- Entity nodes: `"{name}. {summary}. {key attributes}"`
- Relationship edges: the `fact` property text

### Search Flow (`search(graph_id, query, top_k, scope)`)

1. Embed the query via LM Studio
2. Based on `scope`:
   - `"nodes"`: search only entity nodes
   - `"edges"`: search only relationship facts
   - `"both"` (default): search both and merge results
3. Run Neo4j vector similarity (example for nodes):
   ```cypher
   CALL db.index.vector.queryNodes('entity_embeddings', $top_k * 2, $query_embedding)
   YIELD node, score
   WHERE node.graph_id = $graph_id
   RETURN node, score
   LIMIT $top_k
   ```
4. Return deduplicated, score-ranked results

### Fallback

If the embedding endpoint is unreachable, fall back to full-text keyword search + in-memory keyword matching over cached nodes/edges (mirrors the existing `_local_search()` pattern in `zep_tools.py`):

```cypher
CALL db.index.fulltext.queryNodes('entity_text', $query)
YIELD node, score
WHERE node.graph_id = $graph_id
RETURN node, score LIMIT $top_k
```

---

## Service Migration

### Changes Per Service

| Service | Current File | Action | Lines Changed |
|---------|-------------|--------|---------------|
| GraphBuilderService | `graph_builder.py` | Replace `Zep()` with `Neo4jGraphBackend()`. Swap 6 call sites. | ~30 |
| ZepEntityReader | `zep_entity_reader.py` | Rename to `entity_reader.py`. Replace pagination with `get_nodes()`/`get_edges()`. Remove cloud retry logic. | ~40 |
| ZepGraphMemoryUpdater | `zep_graph_memory_updater.py` | Rename to `graph_memory_updater.py`. Replace `graph.add()` with `add_text()`. Keep background queue. | ~15 |
| ZepTools | `zep_tools.py` | Rename to `graph_tools.py`. Replace `graph.search()` with `search()`. Replace node/edge fetching. | ~50 |
| OasisProfileGenerator | `oasis_profile_generator.py` | Replace 2 Zep search calls with `search()`. | ~10 |
| zep_paging | `utils/zep_paging.py` | Delete entirely. Pagination handled inside Neo4jGraphBackend. | -144 |

### Import Updates (file-by-file)

These files import Zep service classes by name and must be updated when services are renamed:

| File | Current Import | New Import |
|------|---------------|------------|
| `services/__init__.py` | `ZepEntityReader`, `ZepGraphMemoryUpdater`, `ZepGraphMemoryManager` | `EntityReader`, `GraphMemoryUpdater`, `GraphMemoryManager` |
| `api/simulation.py` | `from ..services import ZepEntityReader` (lines 12, 71, 102, 137, 474, 1399) | `from ..services import EntityReader` |
| `api/report.py` | `from ..services import ZepToolsService` (lines 955, 999) | `from ..services import GraphToolsService` |
| `services/simulation_runner.py` | `from .zep_graph_memory_updater import ZepGraphMemoryManager` (line 23) | `from .graph_memory_updater import GraphMemoryManager` |
| `services/simulation_manager.py` | `from .zep_entity_reader import ZepEntityReader, FilteredEntities` (line 17) | `from .entity_reader import EntityReader, FilteredEntities` |

### Unchanged

- **API route function signatures and response shapes** — unchanged
- **Frontend** — same REST API, same response shapes
- **Ontology generator** — already uses `LLMClient`, no Zep dependency

---

## Infrastructure

### Docker (Neo4j)

```yaml
# docker-compose.neo4j.yml
services:
  neo4j:
    image: neo4j:5-enterprise
    ports:
      - "7474:7474"
      - "7687:7687"
    environment:
      NEO4J_AUTH: neo4j/mirofish
      NEO4J_ACCEPT_LICENSE_AGREEMENT: "yes"
      NEO4J_PLUGINS: '["apoc"]'
    volumes:
      - neo4j_data:/data

volumes:
  neo4j_data:
```

### Python Dependency

Add to `pyproject.toml`:
```
neo4j>=5.0.0
```

### Environment Variables

Add to `.env`:
```
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=mirofish
EMBEDDING_BASE_URL=http://192.168.0.134:1234/v1
EMBEDDING_MODEL=text-embedding-nomic-embed-text-v1.5
```

### Config Changes

Add to `backend/app/config.py`:
```python
NEO4J_URI = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
NEO4J_USER = os.environ.get('NEO4J_USER', 'neo4j')
NEO4J_PASSWORD = os.environ.get('NEO4J_PASSWORD', 'mirofish')
EMBEDDING_BASE_URL = os.environ.get('EMBEDDING_BASE_URL', '')
EMBEDDING_MODEL = os.environ.get('EMBEDDING_MODEL', 'text-embedding-nomic-embed-text-v1.5')
```

### Health Check

On backend startup, `Neo4jGraphBackend` runs `driver.verify_connectivity()`. If it fails, logs a clear error and sets a flag so graph endpoints return 503 with message "Neo4j is not available". A `/api/health` endpoint reports Neo4j status.

---

## Error Handling

| Scenario | Behavior |
|----------|----------|
| Neo4j connection failure on startup | Clear error message in logs, graph endpoints return 503 |
| LLM extraction failure for a chunk | Retry once; if still fails, mark episode as `failed` with error detail, continue other episodes |
| Malformed JSON from LLM extraction | Schema validate, retry once with stricter prompt, then mark failed |
| Embedding service unreachable | Fall back to full-text keyword search + in-memory keyword matching |
| Duplicate entity during extraction | MERGE on (name, type, graph_id) — update attributes, keep existing UUID |
| Neo4j transaction failure | Retry with exponential backoff (max 3 attempts) |

---

## Implementation Order

1. Docker Neo4j setup + config + health check
2. `base.py` — abstract interface
3. `embedding_service.py` — embedding generation and search
4. `entity_extractor.py` — LLM text-to-graph pipeline with 3K-char chunks
5. `neo4j_backend.py` — full implementation with driver lifecycle
6. Migrate `graph_builder.py`
7. Migrate `entity_reader.py` (rename from zep_entity_reader)
8. Migrate `graph_memory_updater.py` (rename from zep_graph_memory_updater)
9. Migrate `graph_tools.py` (rename from zep_tools)
10. Migrate `oasis_profile_generator.py`
11. Delete `utils/zep_paging.py`
12. Update imports in consuming files:
    - `services/__init__.py` — update re-exports
    - `services/simulation_runner.py` — update ZepGraphMemoryManager import
    - `services/simulation_manager.py` — update ZepEntityReader import
    - `api/simulation.py` — update ZepEntityReader import (5 instantiation sites)
    - `api/report.py` — update ZepToolsService import (2 sites)
13. End-to-end test: upload document → build graph → run simulation → generate report
