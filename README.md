## sqlite-vec-sqlalchemy

Lightweight adapter to store and search vector embeddings in SQLite using sqlite-vec via SQLModel/SQLAlchemy. Ideal for small-to-mid datasets where running a dedicated vector database is overkill.

### Why SQLite for vector search?
For some projects, the dataset is small and the operational cost of running/maintaining a dedicated vector DB (e.g., Chroma, pgvector, etc.) is not justified. SQLite offers a zero-ops, file-based workflow that is perfect for prototyping, local apps, or small services.

- **1–10 records**: You can often skip embeddings entirely.
- **10–1,000 records**: In-memory solutions are usually sufficient.
- **1,000–50,000 records**: You are moving toward production. You need CRUD, durability, and simple tooling. Storing embeddings in SQLite with this project becomes very convenient and productive.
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
```bash
python how_to_use.py
```

This project mirrors the ergonomics of pgvector integrations but targets `sqlite-vec` with SQLModel/SQLAlchemy for a familiar developer experience.


