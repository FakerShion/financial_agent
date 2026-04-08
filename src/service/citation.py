import re
from typing import List, Dict
import numpy as np




class CitationAgent():
    def __init__(self, embed):
        self.embed = embed

    # =========================
    # Main Citation Agent
    # =========================
    def citation_agent(self, answer: str, articles: List[Dict], threshold: float = 0.75):
        """
        articles format:
        [
            {
                "url": "...",
                "content": "full article text"
            }
        ]
        """

        sentences = split_sentences(answer)

        results = {}

        for idx, sentence in enumerate(sentences):

            best_match = None
            best_score = -1
            best_line_number = None

            for article in articles:
                content = article.get("content", "")
                url = article.get("url", "")

                if not content:
                    continue

                lines = build_line_index(content)

                line_idx, score = self.find_best_line(sentence, lines)

                if score > best_score:
                    best_score = score
                    best_match = url
                    best_line_number = line_idx + 1  # human-readable

            # Only include citation if above threshold
            if best_score >= threshold:
                results[f"segment_{idx + 1}"] = {
                    "text": sentence,
                    "citation": {
                        "url": best_match,
                        "line_number": best_line_number,
                        "score": float(best_score)
                    }
                }
            else:
                results[f"segment_{idx + 1}"] = {
                    "text": sentence,
                    "citation": None
                }

        return results


    def find_best_line(self, sentence: str, lines: List[str]):
        sent_emb = self.embed(sentence)

        best_score = -1
        best_idx = -1

        for i, line in enumerate(lines):
            line_emb = self.embed(line)
            score = cosine_similarity(sent_emb, line_emb)

            if score > best_score:
                best_score = score
                best_idx = i

        return best_idx, best_score

def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


# =========================
# Sentence Splitter
# =========================
def split_sentences(text: str) -> List[str]:
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]


# =========================
# Article Line Indexing
# =========================
def build_line_index(article_text: str) -> List[str]:
    """
    Split article into lines (simulate line numbers)
    """
    lines = re.split(r'\n|\.\s+', article_text)
    return [l.strip() for l in lines if l.strip()]
