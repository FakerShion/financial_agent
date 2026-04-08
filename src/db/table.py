from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
Base = declarative_base()


class Memory(Base):
    __tablename__ = "Memory"
    id = Column(Integer, primary_key=True)
    session_id = Column(String)
    user_id = Column(String(50))
    query = Column(Text)
    response = Column(Text)
    embedding = Column(Text)