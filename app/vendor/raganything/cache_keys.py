"""Vendored cache-key helpers from RAG-Anything (MIT).
Original license copied to third_party/licenses/RAG-Anything-MIT-LICENSE.
"""
# mypy: ignore-errors
# ruff: noqa: E501,UP006,UP035
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List


def _generate_multimodal_cache_key(
    self, query: str, multimodal_content: List[Dict[str, Any]], mode: str, **kwargs
) -> str:
    """
    Generate cache key for multimodal query

    Args:
        query: Base query text
        multimodal_content: List of multimodal content
        mode: Query mode
        **kwargs: Additional parameters

    Returns:
        str: Cache key hash
    """
    # Create a normalized representation of the query parameters
    cache_data = {
        "query": query.strip(),
        "mode": mode,
    }

    # Normalize multimodal content for stable caching
    normalized_content = []
    if multimodal_content:
        for item in multimodal_content:
            if isinstance(item, dict):
                normalized_item = {}
                for key, value in item.items():
                    # For file paths, use basename to make cache more portable
                    if key in [
                        "img_path",
                        "image_path",
                        "file_path",
                    ] and isinstance(value, str):
                        normalized_item[key] = Path(value).name
                    # For large content, create a hash instead of storing directly
                    elif (
                        key in ["table_data", "table_body"]
                        and isinstance(value, str)
                        and len(value) > 200
                    ):
                        normalized_item[f"{key}_hash"] = hashlib.md5(
                            value.encode()
                        ).hexdigest()
                    else:
                        normalized_item[key] = value
                normalized_content.append(normalized_item)
            else:
                normalized_content.append(item)

    cache_data["multimodal_content"] = normalized_content

    # Add relevant kwargs to cache data
    relevant_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        in [
            "stream",
            "response_type",
            "top_k",
            "max_tokens",
            "temperature",
            "system_prompt",
            # "only_need_context",
            # "only_need_prompt",
        ]
    }
    cache_data.update(relevant_kwargs)

    # Generate hash from the cache data
    cache_str = json.dumps(cache_data, sort_keys=True, ensure_ascii=False)
    cache_hash = hashlib.md5(cache_str.encode()).hexdigest()

    return f"multimodal_query:{cache_hash}"

def _generate_cache_key(
    self, file_path: Path, parse_method: str = None, **kwargs
) -> str:
    """
    Generate cache key based on file path and parsing configuration

    Args:
        file_path: Path to the file
        parse_method: Parse method used
        **kwargs: Additional parser parameters

    Returns:
        str: Cache key for the file and configuration
    """

    # Get file modification time
    mtime = file_path.stat().st_mtime

    # Create configuration dict for cache key
    config_dict = {
        "file_path": str(file_path.absolute()),
        "mtime": mtime,
        "parser": self.config.parser,
        "parse_method": parse_method or self.config.parse_method,
    }

    # Add relevant kwargs to config
    relevant_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k
        in [
            "lang",
            "device",
            "start_page",
            "end_page",
            "formula",
            "table",
            "backend",
            "source",
        ]
    }
    config_dict.update(relevant_kwargs)

    # Generate hash from config
    config_str = json.dumps(config_dict, sort_keys=True)
    cache_key = hashlib.md5(config_str.encode()).hexdigest()

    return cache_key


def generate_multimodal_cache_key(
    query: str,
    multimodal_content: list[dict[str, Any]],
    mode: str,
    **kwargs: Any,
) -> str:
    return _generate_multimodal_cache_key(
        None,
        query,
        multimodal_content,
        mode,
        **kwargs,
    )


def generate_parse_cache_key(
    file_path: Path,
    *,
    parser: str,
    parse_method: str,
    **kwargs: Any,
) -> str:
    shim = SimpleNamespace(config=SimpleNamespace(parser=parser, parse_method=parse_method))
    return _generate_cache_key(shim, file_path, parse_method=parse_method, **kwargs)
