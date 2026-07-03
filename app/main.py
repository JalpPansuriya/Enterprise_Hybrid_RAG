from functools import lru_cache

from fastapi import FastAPI, HTTPException, status

from app.config import get_settings
from app.pipeline import RagPipeline
from app.schemas import HealthResponse, QueryRequest, QueryResponse


app = FastAPI(title="Enterprise Hybrid RAG Engine", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@app.post("/query")
async def query(request: QueryRequest) -> QueryResponse:
    try:
        return await get_pipeline().answer(request.question, top_k=request.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        status_code = status.HTTP_400_BAD_REQUEST
        if "GEMINI_API_KEY" in str(exc) or "GOOGLE_API_KEY" in str(exc):
            status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@lru_cache
def get_pipeline() -> RagPipeline:
    return RagPipeline(get_settings())
