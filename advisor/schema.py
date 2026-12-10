"""Strict JSON schemas for advisor tool calls.

Pydantic's model_json_schema() emits $ref and anyOf. Anthropic strict tool
use rejects those, so these schemas are built by hand. Category names and
property names are supplied by the caller from the loaded catalog.
"""

from __future__ import annotations

from typing import Any


def filter_tool_schema(categories: list[str], property_names: list[str]) -> dict[str, Any]:
    """Schema for filter extraction. Property keys are the catalog names.

    Category is an enum that includes null and has no type array. Anthropic
    rejects an enum combined with ``type: ["string", "null"]``.
    """
    if categories:
        category: dict[str, Any] = {"enum": [*categories, None]}
    else:
        category = {"type": ["string", "null"]}
    properties = {name: {"type": ["string", "null"]} for name in property_names}
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "category": category,
            "max_price": {"type": ["number", "null"]},
            "min_price": {"type": ["number", "null"]},
            "required_properties": {
                "type": "object",
                "additionalProperties": False,
                "properties": properties,
                "required": list(property_names),
            },
            "product_name": {"type": ["string", "null"]},
            "needs_clarification": {"type": "boolean"},
            "search_query": {"type": "string"},
            "scope": {
                "type": "string",
                "enum": ["in_scope", "out_of_scope", "competitor", "injection"],
            },
        },
        "required": [
            "category",
            "max_price",
            "min_price",
            "required_properties",
            "product_name",
            "needs_clarification",
            "search_query",
            "scope",
        ],
    }


def answer_tool_schema() -> dict[str, Any]:
    """Schema for the shopper-facing answer."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "answer": {"type": "string"},
            "recommendations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "product_number": {"type": "string"},
                        "product_id": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["product_number", "product_id", "reason"],
                },
            },
        },
        "required": ["answer", "recommendations"],
    }
