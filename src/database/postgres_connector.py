"""PostgreSQL database connector with SQLite fallback."""
import psycopg2
from psycopg2.extras import RealDictCursor
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from contextlib import contextmanager
from typing import Optional, Dict, List
import logging
from pathlib import Path

from src.utils.config_loader import get_config

logger = logging.getLogger(__name__)


class PostgreSQLConnector:
    """PostgreSQL database connector class with SQLite fallback."""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize PostgreSQL connection, fallback to SQLite if unavailable."""
        if config is None:
            config = get_config()
        
        db_config = config['database']['postgresql']
        self.use_sqlite = False
        
        # Try PostgreSQL first
        try:
            self.connection_string = (
                f"postgresql://{db_config['user']}:{db_config['password']}"
                f"@{db_config['host']}:{db_config['port']}/{db_config['database']}"
            )
            self.engine = create_engine(self.connection_string, pool_pre_ping=True)
            # Test connection
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Using PostgreSQL database")
        except Exception as e:
            # Fallback to SQLite
            logger.warning(f"PostgreSQL unavailable ({e}), using SQLite instead")
            db_file = Path("feedback_analysis.db")
            self.connection_string = f"sqlite:///{db_file.absolute()}"
            self.engine = create_engine(
                self.connection_string,
                connect_args={"check_same_thread": False}
            )
            self.use_sqlite = True
            logger.info("Using SQLite database (demo mode)")
        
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
            if self.use_sqlite:
                # SQLite returns tuples, need to convert to dict
                columns = result.keys()
                return [dict(zip(columns, row)) for row in result.fetchall()]
            else:
                return [dict(row) for row in result]
    
    def test_connection(self) -> bool:
        """Test database connection."""
        try:
            with self.get_session() as session:
                session.execute(text("SELECT 1"))
            logger.info("PostgreSQL connection successful")
            return True
        except Exception as e:
            logger.error(f"PostgreSQL connection failed: {e}")
            return False

