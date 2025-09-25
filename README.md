## sqlite-vec-sqlalchemy

Lightweight adapter to store and search vector embeddings in SQLite using sqlite-vec via SQLModel/SQLAlchemy. Ideal for small-to-mid datasets where running a dedicated vector database is overkill.

### Why SQLite for vector search?
For some projects, the dataset is small and the operational cost of running/maintaining a dedicated vector DB (e.g., Chroma, pgvector, etc.) is not justified. SQLite offers a zero-ops, file-based workflow that is perfect for prototyping, local apps, or small services.

- **1–10 records**: You can often skip embeddings entirely.
- **10–100 records**: In-memory solutions are usually sufficient.
- **100–50,000 records**: You are moving toward production. You need CRUD, durability, and simple tooling. Storing embeddings in SQLite with this project becomes very convenient and productive.
- **Larger datasets or multimodal with high concurrency**: Prefer a dedicated vector database (pgvector, Chroma, Milvus, etc.). This project is not recommended at that scale.

### Install
- Using pip:
```bash
pip install sqlite-vec-sqlalchemy
```

- Using uv:
```bash
uv add sqlite-vec-sqlalchemy
```

### Usage
See `how_to_use.py` for a minimal, end-to-end example (table definition with `Vector`, inserting embeddings, and running distance queries).

Run the example:
```python
from sqlite_vec_sqlalchemy import Vector, vec_distance_L2, vec_distance_cosine, enable_sqlite_vec
from loguru import logger
from sqlmodel import SQLModel, create_engine, Field, Session, Column, select


engine = create_engine("sqlite:///:memory:", echo=True)
enable_sqlite_vec(engine)  # Enable sqlite-vec extension

class BaseFAQ(SQLModel):
    id: int = Field(default=None, primary_key=True)
    question: str
    answer: str

class MyFAQ(BaseFAQ, table=True):
    embedding_q: list[float] = Field(sa_column=Column(Vector(3)))
    embedding_a: list[float] = Field(sa_column=Column(Vector(3)))

class FAQ(BaseFAQ):
    distance: float | None = None
    @classmethod
    def model_validate2(cls, data: tuple):
        faq, distance = data
        a = cls.model_validate(faq)
        a.distance = distance
        return a


def main() -> None:
    # 建表
    SQLModel.metadata.create_all(engine)

    # 插入示例数据（3 维向量）
    with Session(engine) as session:
        session.add_all([
            MyFAQ(
                question="alex",
                answer="A",
                embedding_q=[1.1, 1.1, 1.1],
                embedding_a=[1.1, 1.1, 1.1],
            ),
            MyFAQ(
                question="brian",
                answer="B",
                embedding_q=[2.2, 2.2, 2.2],
                embedding_a=[2.2, 2.2, 2.2],
            ),
            MyFAQ(
                question="craig",
                answer="C",
                embedding_q=[3.3, 3.3, 3.3],
                embedding_a=[3.3, 3.3, 3.3],
            ),
        ])
        session.commit()

    with Session(engine) as session:
        target = [2.2, 2.2, 2.1]  # also support str "[2.2, 2.2, 2.1]"
        distance_expr = vec_distance_L2(MyFAQ.embedding_q, target).label("distance")
        stmt = select(MyFAQ, distance_expr).order_by(distance_expr)
        res = session.exec(stmt).all()
        res2 = [FAQ.model_validate2(i) for i in res]
        logger.debug(res2)


if __name__ == "__main__":
    main()
```


This project mirrors the ergonomics of pgvector integrations but targets `sqlite-vec` with SQLModel/SQLAlchemy for a familiar developer experience.


