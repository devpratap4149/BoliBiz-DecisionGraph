
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.app.engine.decision_graph import build_decision_graph
from backend.app.schemas.decision import BusinessFact


app = FastAPI(
    title="BoliBiz DecisionGraph API",
    description="Voice-first government interface navigator for MSMEs",
    version="0.3.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class DecisionRequest(BaseModel):
    business_facts: list[BusinessFact] = Field(default_factory=list)
    available_documents: list[str] = Field(default_factory=list)


@app.get("/")
def home():
    return {
        "message": "Welcome to BoliBiz DecisionGraph!",
        "status": "Backend is running",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/api/v1/decision/evaluate")
def evaluate_decision(request: DecisionRequest):
    graph = build_decision_graph(
        business_facts=request.business_facts,
        available_documents=set(request.available_documents),
    )

    return graph.model_dump(mode="json")
