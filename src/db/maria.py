from sqlalchemy import create_engine, Column, Integer, String, Text
from src.db.table import Memory
from sqlalchemy.orm import sessionmaker
import numpy as np

from src.db.faiss import FaissClient

# =========================
# DATABASE (MariaDB)
# =========================
DATABASE_URL = "mysql+pymysql://testuser:testpass@127.0.0.1:3306/testdb"

class MariaClient():
    def __init__(self):
        self.engine = create_engine(DATABASE_URL)
        self.SessionLocal = sessionmaker(bind=self.engine)


    # =========================
    # MEMORY FUNCTIONS
    # =========================

    def get_memory(self, user_id):
        db = self.SessionLocal()
        records = db.query(Memory).filter(Memory.user_id == user_id, Memory.se).all()
        print(records)
        db.close()
        return "\n".join([f"Q:{r.query} A:{r.response}" for r in records[-5:]])


    def save_memory(self, user_id, query, response, embedding_model, faiss_client: FaissClient):
        emb = embedding_model.embed_query(query)
        emb_str = ",".join(map(str, emb))

        db = self.SessionLocal()
        m = Memory(user_id=user_id, query=query, response=response, embedding=emb_str)
        db.add(m)
        db.commit()
        db.close()

        faiss_client.index.add(np.array([emb]).astype("float32"))
        faiss_client.vector_store.append({"query": query, "response": response})


if __name__ == '__main__':
    maria = MariaClient()
    print(maria.get_memory("jade"))