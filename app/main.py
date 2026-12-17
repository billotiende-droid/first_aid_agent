"""First Aid Agent entry point.

API:  uvicorn app.main:app --reload          (from the project root)
"""

from dotenv import load_dotenv

# Must run before the imports below: the provider reads OLLAMA_* env vars when it is imported.
load_dotenv()

from fastapi import FastAPI  

from app.agent.orchestrator import TriageOrchestrator  
from app.schemas.requests import TriageRequest  
from app.schemas.responses import TriageResponse  

# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

app = FastAPI(title="First Aid Agent")
orchestrator = TriageOrchestrator()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# Plain def (not async): the Ollama call blocks, so FastAPI runs this in its thread pool.
@app.post("/triage", response_model=TriageResponse)
def triage(request: TriageRequest) -> TriageResponse:
    return orchestrator.run(request)
