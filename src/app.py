# =========================
# MODERN AGENTIC SYSTEM (LangChain v0.2+ Runnable API)
# FastAPI + MariaDB + FAISS + Retrieval + Evaluation
# =========================

import dotenv
dotenv.load_dotenv()
import os
print(os.environ["OPENAI_API_KEY"])
from fastapi import FastAPI, Depends
from pydantic import BaseModel
from src.prompt.prompt import rewrite_prompt, eval_prompt, reason_prompt
from src.dependency import get_faiss, get_maria, get_llm, get_embedding, get_news_agent
from src.db.maria import MariaClient
from src.db.faiss import FaissClient
from src.lifespan import lifespan
from src.agent.financial_news import NewsRetriever




# =========================
# FASTAPI INIT
# =========================
app = FastAPI(
    title="Financial Agent System",
    lifespan=lifespan
)


class QueryRequest(BaseModel):
    user_id: str
    query: str


# =========================
# MAIN PIPELINE
# =========================
@app.post("/ask")
def ask(req: QueryRequest,
        maria_client: MariaClient =Depends(get_maria),
        faiss_client: FaissClient =Depends(get_faiss),
        llm=Depends(get_llm),
        embedding_model=Depends(get_embedding),
        news_agent: NewsRetriever = Depends(get_news_agent)
        ):
    rewrite_chain = rewrite_prompt | llm
    reason_chain = reason_prompt | llm
    eval_chain = eval_prompt | llm
    trace = {}

    # 1. Long-term memory
    memory = maria_client.get_memory(req.user_id)
    print(memory,"memory")
    trace["memory"] = memory

    # 2. Vector retrieval
    similar = faiss_client.retrieve_similar(req.query, embedding_model)
    print(similar,"similar")
    trace["similar"] = similar

    # 3. Rewrite
    rewritten = rewrite_chain.invoke({
        "history": memory,
        "query": req.query
    }).content
    print(rewritten, "rewritten")
    trace["rewritten"] = rewritten

    # 4. News & reason
    answer = news_agent.run_agent_with_hallucination_check(rewritten)
    trace["news"] = answer


    # 6. Evaluation
    evaluation = eval_chain.invoke({
        "answer": answer
    }).content
    trace["evaluation"] = evaluation


    # 7. Save
    maria_client.save_memory(req.user_id, req.query, answer, embedding_model, faiss_client)

    return {
        "query": req.query,
        "rewritten": rewritten,
        "answer": answer,
        "evaluation": evaluation,
        "trace": trace
    }


# =========================
# RUN
# uvicorn app:app --reload
# =========================
