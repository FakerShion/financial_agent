from langchain_core.prompts import PromptTemplate

rewrite_prompt = PromptTemplate.from_template("""
You are a Query Rewriter. Your task is to transform a user's current question into a more complete, context-aware, and retrieval-optimized query specifically for financial information search.

Inputs:
1. User Query Input: {query}\n
The user's current question, which may be short, ambiguous, or incomplete.

2. Long-term Conversation History: {history}\n
The full conversation history, which may contain user preferences, prior financial discussions, and relevant background.

3. Relevant High-Similarity Chunks: {similar}\n
Previously retrieved text segments that are highly relevant to the current query.

Your Objectives:
- Context Completion:
  Resolve ambiguity and references (e.g., "this stock", "that strategy") using the conversation history and relevant chunks.

- Memory Integration:
  Incorporate relevant user preferences or past financial context (e.g., risk tolerance, asset interests, market focus) when appropriate.
  Do not hallucinate information that is not present.

- Financial Semantic Enhancement:
  Clarify financial entities (e.g., stocks, indices, asset classes, strategies).
  Add meaningful financial keywords (e.g., valuation, volatility, returns, risk, macroeconomic factors).

- Retrieval Optimization:
  Produce a clear, specific, and information-dense query suitable for search or vector retrieval.
  Avoid vague expressions like "this" or "that".

Output Requirements:
- Output must be in JSON format
- Do NOT output any text outside JSON
- Use English
- The JSON must contain exactly one field: "rewritten_query"

Output Format:
{
  "rewritten_query": "<Rewritten Query>"
}
""")



eval_prompt = PromptTemplate.from_template("""
You are an expert evaluation agent for assessing the quality of answers generated from retrieved articles.

Inputs:
1. answer: {answer}\n.
2. query: {query}\n.
3. articles: {articles}\n.

Your task:
- Evaluate the answer along multiple dimensions:
  1. relevance: How well does the answer address the query? (0.0-1.0)
  2. groundedness: How much of the answer is supported by the provided articles? (0.0-1.0)
  3. completeness: Does the answer cover the key aspects of the query? (0.0-1.0)
  4. hallucination_risk: Is there any information in the answer not supported by sources? (0.0-1.0)
- Compute an overall_score (0.0-1.0) as a weighted combination (relevance 0.4, groundedness 0.4, completeness 0.2)
- Provide a list of issues or feedback if any dimension is below 0.7
- Output strictly in JSON with the following fields:

Output JSON format:
{
  "relevance": <float>,
  "groundedness": <float>,
  "completeness": <float>,
  "hallucination_risk": <float>,
  "overall_score": <float>,
  "issues": [<list of issues or empty list>]
}

Rules:
- Round all scores to 2 decimal places
- Do not include any text outside the JSON
""")


refine_prompt = PromptTemplate.from_template("""
You are an expert assistant tasked with **refining an answer** to improve its quality, completeness, and groundedness.

Inputs:
1. query: The original user query. {query}
2. articles: A list of retrieved articles. Each article has:
   - url
   - content {articles}
3. previous_answer: The answer previously generated. {answer}
4. evaluation_score: A dictionary with the evaluation result of the previous answer:
   - relevance (0.0-1.0)
   - groundedness (0.0-1.0)
   - completeness (0.0-1.0)
   - hallucination_risk (0.0-1.0)
   - overall_score (0.0-1.0)
   - issues (list of feedback) {evaluation}

Your Task:
- Produce a **refined answer** that improves on the previous answer.
- Address all issues indicated in evaluation_score['issues'].
- Make sure the refined answer:
  - Remains grounded in the provided articles.
  - Increases relevance, completeness, and reduces hallucination.
  - Is factually accurate and concise.
- Do **not** add information not supported by the articles.
- Output **only the refined answer** in natural language, no JSON or explanations.

Example:

query: "Is Tesla a good investment now?"
articles:
- url: https://news.com/article1
  content: "Tesla stock is volatile due to macroeconomic pressure including rising interest rates."
- url: https://news.com/article2
  content: "The global EV market is competitive with companies like BYD and Ford. Analysts still see long-term growth for Tesla."

previous_answer: "Tesla might be a good investment."
evaluation_score: {
  "relevance": 0.75,
  "groundedness": 0.65,
  "completeness": 0.6,
  "hallucination_risk": 0.2,
  "overall_score": 0.67,
  "issues": ["groundedness low", "completeness low"]
}

Refined Answer:
"Tesla may be a promising investment due to its long-term growth potential in the EV market. However, its stock is currently volatile because of rising interest rates and strong competition from companies like BYD and Ford. Investors should consider these factors before making a decision."
""")