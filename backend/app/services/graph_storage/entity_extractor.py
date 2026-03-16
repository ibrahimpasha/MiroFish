"""
Entity & relationship extraction via LLM (Qwen 9B on LM Studio).
"""

import json
from typing import Optional

from ...utils.llm_client import LLMClient
from ...utils.logger import get_logger

logger = get_logger("graph_storage.entity_extractor")

# Maximum characters per chunk sent to the LLM
_MAX_CHUNK_CHARS = 100000

_SYSTEM_PROMPT = """\
You are a knowledge-graph entity extractor. You receive text and an ontology schema.
Your task: extract all entities and relationships from the text that match the ontology types.

CRITICAL: Your entire response must be a single JSON object. No markdown, no explanation, no headers.

Output format (respond with ONLY this JSON structure):
{"entities":[{"name":"entity name","type":"EntityType from ontology","summary":"one sentence description","attributes":{}}],"relationships":[{"source":"source entity name","target":"target entity name","type":"RELATIONSHIP_TYPE from ontology","fact":"description of the relationship"}]}"""

_RETRY_SYSTEM_PROMPT = """\
You must respond with ONLY a JSON object. No text before or after.
{"entities":[{"name":"str","type":"str","summary":"str","attributes":{}}],"relationships":[{"source":"str","target":"str","type":"str","fact":"str"}]}"""


class EntityExtractor:
    """Extract structured entities and relationships from text using an LLM."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm = llm_client or LLMClient()

    def extract(self, text_chunk: str, ontology_json: str) -> dict:
        """
        Extract entities and relationships from *text_chunk* guided by *ontology_json*.

        Returns ``{"entities": [...], "relationships": [...]}``.
        """
        chunk = text_chunk[:_MAX_CHUNK_CHARS]

        user_msg = (
            f"Ontology:\n{ontology_json}\n\n"
            f"Text:\n{chunk}"
        )

        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        # First attempt
        try:
            result = self.llm.chat_json(messages, temperature=0.1, max_tokens=16384)
            if self._validate(result):
                return result
            logger.warning("First extraction had missing fields, retrying")
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("First extraction failed (%s), retrying", exc)

        # Retry with stricter prompt
        retry_messages = [
            {"role": "system", "content": _RETRY_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            result = self.llm.chat_json(retry_messages, temperature=0.0, max_tokens=16384)
            if self._validate(result):
                return result
        except (ValueError, json.JSONDecodeError) as exc:
            logger.error("Retry extraction also failed: %s", exc)

        # Return empty on total failure
        logger.error("Entity extraction failed after retry, returning empty")
        return {"entities": [], "relationships": []}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate(data: dict) -> bool:
        """Check that the response has the required structure."""
        if not isinstance(data, dict):
            return False
        entities = data.get("entities")
        relationships = data.get("relationships")
        if not isinstance(entities, list) or not isinstance(relationships, list):
            return False

        required_entity_keys = {"name", "type", "summary"}
        for ent in entities:
            if not isinstance(ent, dict):
                return False
            if not required_entity_keys.issubset(ent.keys()):
                return False

        required_rel_keys = {"source", "target", "type", "fact"}
        for rel in relationships:
            if not isinstance(rel, dict):
                return False
            if not required_rel_keys.issubset(rel.keys()):
                return False

        return True
