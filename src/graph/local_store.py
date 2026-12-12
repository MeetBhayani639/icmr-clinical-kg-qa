import sqlite3
import threading
from pathlib import Path


class LocalStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.local = threading.local()

    def connection(self):
        if not hasattr(self.local, "db"):
            self.local.db = sqlite3.connect(self.db_path)
            self.local.db.row_factory = sqlite3.Row
        return self.local.db

    def initialize(self):
        db = self.connection()
        db.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY, title TEXT, publisher TEXT, specialty TEXT,
            source_url TEXT, publication_date TEXT, version TEXT, filename TEXT,
            local_path TEXT, checksum TEXT, processing_status TEXT, authority TEXT
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id TEXT PRIMARY KEY, document_id TEXT, document_title TEXT, filename TEXT,
            page INTEGER, text TEXT, status TEXT,
            FOREIGN KEY(document_id) REFERENCES documents(id)
        );
        CREATE TABLE IF NOT EXISTS entities (
            id TEXT PRIMARY KEY, name TEXT, category TEXT, document_id TEXT,
            page INTEGER, status TEXT
        );
        CREATE TABLE IF NOT EXISTS relationships (
            source_id TEXT, relationship TEXT, target_id TEXT,
            PRIMARY KEY(source_id, relationship, target_id)
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_text ON chunks(text);
        CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
        """)
        db.commit()

    def reset(self):
        db = self.connection()
        db.executescript("DELETE FROM relationships; DELETE FROM entities; DELETE FROM chunks; DELETE FROM documents;")
        db.commit()

    def add_documents(self, registry):
        db = self.connection()
        db.executemany("""
        INSERT OR REPLACE INTO documents VALUES (
            :document_id,:title,:publisher,:specialty,:source_url,:publication_date,
            :version,:filename,:local_path,:checksum,:processing_status,:authority)
        """, registry)
        db.commit()

    def add_chunks(self, chunks):
        db = self.connection()
        db.executemany("""
        INSERT OR REPLACE INTO chunks
        (id,document_id,document_title,filename,page,text,status)
        VALUES (:id,:document_id,:document_title,:filename,:page,:text,:status)
        """, chunks)
        db.commit()

    def counts(self):
        db = self.connection()
        chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        entities = db.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
        documents = db.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        relationships = db.execute("SELECT COUNT(*) FROM relationships").fetchone()[0]
        return {
            "total_nodes": chunks + entities + documents,
            "nodes_by_category": {
                "Guideline": documents,
                "ClinicalChunk": chunks,
                "Entity": entities,
            },
            "relationships": relationships,
            "processed_documents": documents,
        }
