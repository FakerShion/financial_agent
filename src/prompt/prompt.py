from langchain_core.prompts import PromptTemplate

rewrite_prompt = PromptTemplate.from_template("""
Rewrite the query into a standalone financial question.
History:\n{history}\n
Query:\n{query}
""")



eval_prompt = PromptTemplate.from_template("""
Evaluate the answer:
- correctness
- completeness
- clarity

Return JSON with score (0-1) and issues.

Answer:\n{answer}
""")