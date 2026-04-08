# -*- coding: utf-8 -*-
from langchain_core.agents import initialize_agent, Tool
from langchain_core.agents import AgentType
from langchain_openai.chat_models import ChatOpenAI
import requests
import datetime
import os
from typing import List, Dict
import json
import time


class NewsRetriever():
    def __init__(self, llm_client):
        self.llm = llm_client
        self.news_tool = Tool(
            name="NewsSearch",
            func=self.search_news,
            description="Searches financial news for a given company or industry in the last N days."
        )
        self.event_tool = Tool(
            name="EventExtraction",
            func=self.extract_events,
            description="Extract structured financial events from news JSON."
        )
        self.storyline_tool = Tool(
            name="StorylineBuilder",
            func=self.build_storyline,
            description="Construct a causal storyline from extracted financial events."
        )

        self.impact_tool = Tool(
            name="ImpactAnalysis",
            func=self.analyze_impact,
            description="Analyze the impact of financial events storyline."
        )
        self.tools = [self.news_tool, self.event_tool, self.storyline_tool, self.impact_tool]
        self.agent = initialize_agent(
            tools=self.tools,
            llm=llm_client,
            agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
            verbose=True
        )

    def run_agent_with_hallucination_check(self, user_query: str, max_iterations: int = 2):
        # Step 1: Search news
        news_json = self.search_news(user_query)

        # Iterative loop: generate -> check hallucination -> fix
        for i in range(max_iterations):
            print(f"\n--- Iteration {i + 1} ---")
            # Step 2~4: Agent generates answer
            answer = self.agent.run(user_query)

            # Step 5: Hallucination check
            hallucination_report = self.hallucination_check(answer, news_json)
            print("\nHallucination Report:\n", hallucination_report)

            # If report contains hallucinations, retry with clarification
            if "Not supported / hallucinated" in hallucination_report:
                print("Hallucination detected. Asking Agent to regenerate answer with only news-supported info...\n")
                # Append clarification to user query
                user_query = user_query + " Please only use facts from the recent financial news provided."
                time.sleep(1)  # optional short pause to avoid API overload
            else:
                print("\nFinal Answer (Hallucination-Free):\n", answer)
                return answer
        print("\nMaximum iterations reached. Returning last answer:\n", answer)
        return answer

    def hallucination_check(self, answer: str, news_json: str) -> str:
        prompt = f"""
                You are a financial fact-checker.
                Check if the following answer contains hallucinated statements not supported by the news data.
                Answer:
                {answer}
            
                News Data (JSON):
                {news_json}
            
                Mark each statement as:
                - Supported by news
                - Not supported / hallucinated
                Output a concise summary of potential hallucinations.
                """
        result = self.llm.predict(prompt)
        return result


    # ------------------------------
    # 1️⃣ News Search Tool
    # ------------------------------
    def search_news(self, query: str, days: int = 7, max_results: int = 10) -> str:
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



    # ------------------------------
    # 2️⃣ Event Extraction Tool
    # ------------------------------
    def extract_events(self, news_json: str) -> str:
        news_items = json.loads(news_json)
        llm = ChatOpenAI(model_name="gpt-4", temperature=0)
        events = []
        for item in news_items:
            text = f"{item['title']}. {item['description']}"
            prompt = f"""
    Extract the key financial event from the news. Output JSON with keys:
    - entity
    - event_type (earnings, merger, guidance, regulation, lawsuit, macro, product_launch, supply_chain)
    - direction (positive, negative, neutral)
    - magnitude (strong, medium, weak)
    - timestamp (YYYY-MM-DD)
    - summary
    
    News Text: {text}
    """
            response = llm.predict(prompt)
            try:
                event = json.loads(response)
                events.append(event)
            except:
                events.append({
                    "entity": "unknown",
                    "event_type": "unknown",
                    "direction": "neutral",
                    "magnitude": "medium",
                    "timestamp": item['publishedAt'][:10],
                    "summary": item['title']
                })
        return json.dumps(events, indent=2)


    # ------------------------------
    # 3️⃣ Storyline Tool
    # ------------------------------
    def build_storyline(self, events_json: str) -> str:
        events = json.loads(events_json)
        events_sorted = sorted(events, key=lambda x: x['timestamp'])
        llm = ChatOpenAI(model_name="gpt-4", temperature=0)
        prompt = f"""
    You are a financial analyst. Build a concise causal storyline from the following events.
    List cause → effect chain, one line per step.
    
    Events: {events_sorted}
    """
        storyline = llm.predict(prompt)
        return storyline



    # ------------------------------
    # 4️⃣ Impact Analysis Tool
    # ------------------------------
    def analyze_impact(self, storyline: str) -> str:
        llm = self.llm
        prompt = f"""
    You are a financial analyst. Based on this storyline, provide:
    1. What happened
    2. Why it matters
    3. Short-term impact (1-7 days)
    4. Mid-term impact (1-3 months)
    5. Long-term outlook (6-12 months)
    
    Storyline:
    {storyline}
    """
        impact = llm.predict(prompt)
        return impact
