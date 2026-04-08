from fastapi import Request
def get_maria(request: Request):
    return request.app.state.maria_client

def get_faiss(request: Request):
    return request.app.state.faiss_client

def get_llm(request: Request):
    return request.app.state.llm

def get_embedding(request: Request):
    return request.app.state.embedding_model


def get_news_agent(request: Request):
    return request.app.state.financial_news_agent

def get_news_retriever(request: Request):
    return request.app.state.news_retriever

def get_citation_agent(request: Request):
    return request.app.state.citation_agent