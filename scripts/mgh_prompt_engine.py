#!/usr/bin/env python3
"""Backward-compatible wrapper around `rosetta_prompt_engine.py` for existing mgh pilot scripts."""
from __future__ import annotations

from rosetta_prompt_engine import (  # noqa: F401
    AQU2727Retriever,
    CAP_ENTITY_RE,
    EN_STOPWORDS,
    NEGATION_WORDS_EN,
    NUM_RE,
    StatisticalSubwordIBM1,
    WORD_RE,
    build_forward_prompt,
    build_reverse_prompt,
    morph_views,
    norm_nfc,
    tokenize,
)
