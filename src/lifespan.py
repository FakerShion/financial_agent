from fastapi import FastAPI
from src.db.maria import MariaClient
from src.db.faiss import FaissClient
from src.agent.financial_news import NewsRetriever

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


async def startup_event(app: FastAPI):
    # 1. LLM
    app.state.llm = ChatOpenAI(temperature=0.2)
    app.state.embedding_model = OpenAIEmbeddings()
    # 2. Prompts
    app.state.maria_client = MariaClient()
    # 3. FAISS Vector store
    app.state.faiss_client = FaissClient()
    # 4. Embeddings
    app.state.financial_news_agent = NewsRetriever(app.state.llm)

    print("Startup: LLM, FAISS index initialized!")

def shutdown_event(app: FastAPI):
    print("Shutting down...")

async def lifespan(app: FastAPI):
    await startup_event(app)
    yield
    shutdown_event(app)

