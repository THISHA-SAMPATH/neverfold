"""HTTP entry point."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"]


app = FastAPI(title="NeverFold")


@app.get("/health")
async def health() -> HealthResponse:
    """Report that the process is up. Does not check the database."""
    return HealthResponse(status="ok")
