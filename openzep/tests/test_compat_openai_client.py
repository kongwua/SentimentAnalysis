import asyncio
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import openai
from graphiti_core.prompts.extract_edges import ExtractedEdges
from graphiti_core.prompts.extract_nodes import ExtractedEntities

from engine.compat_openai_client import CompatOpenAIGenericClient


class CompatOpenAIClientTests(unittest.TestCase):
    def test_wraps_single_edge_payload_for_extracted_edges(self):
        payload = {
            "source_entity_name": "Alice",
            "target_entity_name": "Bob",
            "relation_type": "KNOWS",
            "fact": "Alice knows Bob",
            "valid_at": None,
            "invalid_at": None,
        }

        normalized = CompatOpenAIGenericClient._normalize_payload(
            payload,
            ExtractedEdges,
            [],
        )

        self.assertEqual(list(normalized.keys()), ["edges"])
        self.assertEqual(len(normalized["edges"]), 1)
        self.assertEqual(normalized["edges"][0]["relation_type"], "KNOWS")

    def test_wraps_nested_single_edge_payload_for_extracted_edges(self):
        payload = {
            "edges": {
                "source_entity_name": "Alice",
                "target_entity_name": "Bob",
                "relation_type": "KNOWS",
                "fact": "Alice knows Bob",
                "valid_at": None,
                "invalid_at": None,
            }
        }

        normalized = CompatOpenAIGenericClient._normalize_payload(
            payload,
            ExtractedEdges,
            [],
        )

        self.assertEqual(len(normalized["edges"]), 1)
        self.assertEqual(normalized["edges"][0]["fact"], "Alice knows Bob")

    def test_wraps_entity_list_and_maps_entity_type_names(self):
        payload = [
            {
                "entity_name": "Alice",
                "entity_type_name": "Person",
            }
        ]
        messages = [
            type(
                "Message",
                (),
                {
                    "content": """
<ENTITY TYPES>
[{"entity_type_name":"Person","entity_type_id":7}]
</ENTITY TYPES>
""",
                },
            )()
        ]

        normalized = CompatOpenAIGenericClient._normalize_payload(
            payload,
            ExtractedEntities,
            messages,
        )

        self.assertEqual(len(normalized["extracted_entities"]), 1)
        self.assertEqual(normalized["extracted_entities"][0]["name"], "Alice")
        self.assertEqual(normalized["extracted_entities"][0]["entity_type_id"], 7)

    def test_retries_rate_limit_then_succeeds(self):
        client = CompatOpenAIGenericClient.__new__(CompatOpenAIGenericClient)
        client.client = MagicMock()
        client.client.chat = MagicMock()
        client.client.chat.completions = MagicMock()
        client.client.chat.completions.create = AsyncMock()
        client.client.chat.completions.create.side_effect = [
            openai.RateLimitError(
                "rate limited",
                response=MagicMock(headers={"retry-after": "1"}),
                body=None,
            ),
            MagicMock(
                choices=[
                    MagicMock(
                        message=MagicMock(content='{"edges": []}')
                    )
                ]
            ),
        ]
        client.model = None
        client.temperature = 0
        client.max_tokens = 256

        message = type("Message", (), {"role": "user", "content": "hello"})()

        with patch("engine.compat_openai_client.asyncio.sleep", new=AsyncMock()) as sleep_mock:
            result = asyncio.run(
                client._generate_response([message], response_model=ExtractedEdges)
            )

        self.assertEqual(result, {"edges": []})
        self.assertEqual(client.client.chat.completions.create.await_count, 2)
        sleep_mock.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
