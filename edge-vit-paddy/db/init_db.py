"""
db/init_db.py
-------------
Initialize and create all database tables.

Usage:
    python db/init_db.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from db.database import engine, DB_URL
from db.models import Base

logger = logging.getLogger(__name__)


def init_database(target_engine=None):
    """Create all tables in the specified or default engine."""
    eng = target_engine or engine
    logger.info("Initializing database schema on: %s", DB_URL)
    Base.metadata.create_all(bind=eng)
    logger.info("All tables created successfully.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    init_database()
