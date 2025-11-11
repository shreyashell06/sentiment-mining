"""SQLite database connector for demo mode (no server required)."""
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from contextlib import contextmanager
from typing import Optional, Dict, List
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class SQLiteConnector:
    """SQLite database connector class (for demo/testing)."""
    
    def __init__(self, db_path: str = "feedback_analysis.db"):
        """Initialize SQLite connection."""
        db_file = Path(db_path)
        self.connection_string = f"sqlite:///{db_file.absolute()}"
        
        self.engine = create_engine(
            self.connection_string,
            connect_args={"check_same_thread": False}
        )
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
    
    @contextmanager
    def get_session(self):
        """Get database session context manager."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
    
    def execute_query(self, query: str, params: Optional[Dict] = None) -> List[Dict]:
        """Execute a SQL query and return results."""
        with self.get_session() as session:
            result = session.execute(text(query), params or {})
            columns = result.keys()
            return [dict(zip(columns, row)) for row in result.fetchall()]
    
    def test_connection(self) -> bool:
        """Test database connection."""
        try:
            with self.get_session() as session:
                session.execute(text("SELECT 1"))
            logger.info("SQLite connection successful")
            return True
        except Exception as e:
            logger.error(f"SQLite connection failed: {e}")
            return False




