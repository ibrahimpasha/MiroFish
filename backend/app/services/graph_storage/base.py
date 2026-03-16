"""
Abstract base class for graph storage backends.
"""

from abc import ABC, abstractmethod
from typing import Optional


class GraphStorageBackend(ABC):
    """Abstract interface for knowledge graph storage."""

    @abstractmethod
    def create_graph(self, graph_id: str, name: str, description: str) -> dict:
        """Create a new graph container."""
        ...

    @abstractmethod
    def delete_graph(self, graph_id: str) -> None:
        """Delete a graph and all its data."""
        ...

    @abstractmethod
    def set_ontology(
        self, graph_id: str, entity_types_json: str, edge_types_json: str
    ) -> None:
        """Store ontology definition (entity types + edge types) for a graph."""
        ...

    @abstractmethod
    def add_episodes(self, graph_id: str, episodes: list[dict]) -> list[str]:
        """
        Async ingest text episodes into the graph.

        Each episode dict should contain at least a ``text`` field.
        Returns a list of episode UUIDs whose processing status can be
        polled via :meth:`get_episode_status`.
        """
        ...

    @abstractmethod
    def get_episode_status(self, episode_id: str) -> dict:
        """
        Return episode processing status.

        Returns dict with keys: uuid, status (pending/processing/processed/failed),
        created_at, error.
        """
        ...

    @abstractmethod
    def get_nodes(
        self, graph_id: str, limit: int = 100, cursor: Optional[str] = None
    ) -> list[dict]:
        """Paginated node retrieval."""
        ...

    @abstractmethod
    def get_edges(
        self, graph_id: str, limit: int = 100, cursor: Optional[str] = None
    ) -> list[dict]:
        """Paginated edge retrieval."""
        ...

    @abstractmethod
    def get_node(self, node_id: str) -> dict:
        """Single node lookup by UUID."""
        ...

    @abstractmethod
    def get_node_edges(self, node_id: str) -> list[dict]:
        """Return all edges connected to a node."""
        ...

    @abstractmethod
    def search(
        self,
        graph_id: str,
        query: str,
        top_k: int = 10,
        scope: str = "both",
    ) -> dict:
        """
        Semantic search over the graph.

        Args:
            scope: "nodes", "edges", or "both".

        Returns dict with ``nodes`` and/or ``edges`` lists ranked by relevance.
        """
        ...

    @abstractmethod
    def add_text(self, graph_id: str, text: str) -> str:
        """Single text ingestion (convenience wrapper around add_episodes)."""
        ...

    @abstractmethod
    def get_graph_data(self, graph_id: str) -> dict:
        """
        Full graph export with nodes, edges, and temporal fields.
        """
        ...
