"""
FastAPI application entrypoint.

Wires together all route modules and enables CORS so the separate
frontend (plain HTML/JS or React, served from a different origin during
local development) can call this API.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api import routes_export, routes_query, routes_tasks, routes_upload

app = FastAPI(
    title="AI Research Assistant API",
    description="Backend API for uploading research papers and querying them via RAG.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your actual frontend origin before deploying
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(routes_upload.router, tags=["Upload"])
app.include_router(routes_query.router, tags=["Query"])
app.include_router(routes_tasks.router, tags=["Tasks"])
app.include_router(routes_export.router, tags=["Export"])


@app.get("/health")
async def health_check():
    return {"status": "ok"}