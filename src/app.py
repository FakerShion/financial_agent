# =========================
# MODERN AGENTIC SYSTEM (LangChain v0.2+ Runnable API)
# FastAPI + MariaDB + FAISS + Retrieval + Evaluation
# =========================

import dotenv

from src.service.retrival import NewsRetriever

dotenv.load_dotenv()
import os
print(os.environ["OPENAI_API_KEY"])
from fastapi import FastAPI, Depends
from pydantic import BaseModel
from src.prompt.prompt import rewrite_prompt, eval_prompt, refine_prompt
from src.dependency import get_faiss, get_maria, get_llm, get_embedding, get_news_agent, get_news_retriever, get_citation_agent
from src.db.maria import MariaClient
from src.db.faiss import FaissClient
from src.service.citation import CitationAgent
from src.lifespan import lifespan
from src.service.financial_news import NewsAnalysis
from src.service.evaluation import handle_evaluation, fallback_response
import asyncio




# =========================
# FASTAPI INIT
# =========================
app = FastAPI(
    title="Financial Agent System",
    lifespan=lifespan
)


class QueryRequest(BaseModel):
    user_id: str
    session_id: str
    query: str


# =========================
# MAIN PIPELINE
# =========================
@app.post("/ask")
async def ask(req: QueryRequest,
        maria_client: MariaClient =Depends(get_maria),
        faiss_client: FaissClient =Depends(get_faiss),
        llm=Depends(get_llm),
        embedding_model=Depends(get_embedding),
        news_analysis_agent: NewsAnalysis = Depends(get_news_agent),
        news_retriever: NewsRetriever = Depends(get_news_retriever),
        citation_agent: CitationAgent = Depends(get_citation_agent)
        ):
    rewrite_chain = rewrite_prompt | llm
    eval_chain = eval_prompt | llm
    refine_chain = refine_prompt | llm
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
        "query": req.query,
        "similar": similar,
    }).content
    print(rewritten, "rewritten")
    trace["rewritten"] = rewritten

    #4. retrieve
    news = news_retriever.enhanced_news_search(rewritten, top_k=5)
    trace["news"] = news

    eval_action = "none"
    answer = ""
    evaluation_result = {}
    retry = 0
    while retry < 3:
        retry += 1
        if eval_action == "refine":
            answer = refine_chain.ainvoke({
                "answer": answer,
                "query": rewritten,
                "articles": news,
                "evaluation": evaluation_result,
            }).content
        elif eval_action == "regenerate":
            news = news_retriever.enhanced_news_search(rewritten, top_k=10)
            trace["news"] = news
            answer = news_analysis_agent.run_agent_with_hallucination_check(rewritten, news)
        elif eval_action == "none":
            answer = news_analysis_agent.run_agent_with_hallucination_check(rewritten, news)
        elif eval_action == "accept":
            trace["answer"] = answer
            trace["evaluation"] = evaluation_result
            break
        evaluation_result = eval_chain.ainvoke({"answer": answer}).content
        eval_action = handle_evaluation(evaluation_result)
    if retry == 3:
        answer = fallback_response()
        trace["answer"] = answer
        citation = ""
    else:
        citation = citation_agent.citation_agent(answer, news)
    trace["citation"] = citation

    # 7. Save
    maria_client.save_memory(req.user_id, req.query, answer, embedding_model, faiss_client)

    return {
        "query": req.query,
        "rewritten": rewritten,
        "answer": answer,
        "evaluation": evaluation_result,
        "trace": trace,
        "result": citation
    }


# =========================
# RUN
# uvicorn app:app --reload
# =========================
