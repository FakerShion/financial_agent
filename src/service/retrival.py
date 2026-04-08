import os

import requests
from collections import defaultdict
from typing import List, Dict
import numpy as np
import json
import datetime

class NewsRetriever():
    def __init__(self, embed):
        self.embed = embed

    def enhanced_news_search(self, query: str, top_k: int = 10):

        # Step 2: Extract entities
        entities = extract_entities(query)

        # Step 3: Graph expansion
        expanded_entities = graph_expand(entities)

        # Step 4: Build NewsAPI query
        news_query = " OR ".join(expanded_entities)

        # Step 5: Fetch news
        articles = newsapi_search(news_query)

        # Step 6: Embed query
        query_emb = self.embed(query)

        scored = []

        for article in articles:
            content = (article.get("title", "") + " " +
                       article.get("description", ""))

            if not content.strip():
                continue

            article_emb = self.embed(content)

            sim = cosine_similarity(query_emb, article_emb)
            ent_score = entity_overlap(content, entities)
            graph_score = graph_relevance(content, entities)

            final_score = (
                    0.5 * sim +
                    0.3 * ent_score +
                    0.2 * graph_score
            )

            scored.append({
                "score": final_score,
                "title": article.get("title"),
                "url": article.get("url"),
                "content": content
            })

        # Step 7: Sort
        ranked = sorted(scored, key=lambda x: x["score"], reverse=True)

        return ranked[:top_k]



def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# =========================
# 1. ENTITY EXTRACTION
# =========================
def extract_entities(query: str) -> Dict:
    """
    Replace this with LLM or NER model in production
    """
    entities = {
        "companies": [],
        "tickers": [],
        "macro": [],
        "topics": []
    }

    q = query.lower()

    if "tesla" in q:
        entities["companies"].append("Tesla")
        entities["tickers"].append("TSLA")

    if "interest rate" in q:
        entities["macro"].append("interest rates")

    if "ev" in q or "electric vehicle" in q:
        entities["topics"].append("electric vehicles")

    return entities


# =========================
# 2. GRAPH (LIGHTWEIGHT)
# =========================
GRAPH = {
    "Tesla": ["TSLA", "Elon Musk", "electric vehicles", "EV market", "Ford", "BYD"],
    "TSLA": ["Tesla"],
    "electric vehicles": ["EV market", "battery supply chain", "Ford", "BYD"],
    "interest rates": ["inflation", "Federal Reserve", "growth stocks"],
}


def graph_expand(entities: Dict) -> List[str]:
    expanded = set()

    for group in entities.values():
        for e in group:
            expanded.add(e)
            if e in GRAPH:
                expanded.update(GRAPH[e])

    return list(expanded)


# =========================
# 3. NEWSAPI SEARCH
# =========================
def newsapi_search(self, query: str, days: int = 7, max_results: int = 10) -> str:
        from_date = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
        NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
        url = f"https://newsapi.org/v2/everything?q={query}&from={from_date}&sortBy=publishedAt&language=en&pageSize={max_results}&apiKey={NEWSAPI_KEY}"
        resp = requests.get(url)
        data = resp.json()
        articles = data.get("articles", [])
        # 简化输出
        results = []
        for a in articles:
            results.append({
                "title": a["title"],
                "description": a["description"],
                "publishedAt": a["publishedAt"],
                "url": a["url"]
            })
        return json.dumps(results, indent=2)


# =========================
# 4. ENTITY MATCHING
# =========================
def entity_overlap(article_text: str, entities: Dict) -> float:
    text = article_text.lower()
    score = 0

    for group in entities.values():
        for e in group:
            if e.lower() in text:
                score += 1

    return score


# =========================
# 5. GRAPH RELEVANCE
# =========================
def graph_relevance(article_text: str, entities: Dict) -> float:
    text = article_text.lower()
    score = 0

    for group in entities.values():
        for e in group:
            if e in GRAPH:
                for neighbor in GRAPH[e]:
                    if neighbor.lower() in text:
                        score += 0.5

    return score
