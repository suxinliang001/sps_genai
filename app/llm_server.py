"""Lightweight deployment of just the two new LLM endpoints."""

from fastapi import FastAPI
from app.llm_api import router

app = FastAPI(title="Assignment 5 - GPT-2 reinforcement learning")
app.include_router(router)
