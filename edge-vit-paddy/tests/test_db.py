"""
tests/test_db.py
----------------
Unit tests for database layer (CRUD operations, models, in-memory SQLite).
"""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from db.models import Base, Prediction, Report
from db.crud import (
    create_prediction,
    get_predictions,
    get_prediction_by_id,
    delete_prediction,
    get_statistics,
    create_report,
)


@pytest.fixture
def in_memory_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


class TestDatabaseCRUD:
    def test_create_and_get_prediction(self, in_memory_db):
        pred = create_prediction(
            db=in_memory_db,
            predicted_class="Leaf Blast",
            confidence=0.92,
            all_scores={"Leaf Blast": 0.92, "Brown Spot": 0.05, "Healthy": 0.03},
            is_diseased=True,
            session_id="test-session-123",
            inference_time_ms=12.5,
        )
        assert pred.id is not None
        assert pred.predicted_class == "Leaf Blast"

        fetched = get_prediction_by_id(in_memory_db, pred.id)
        assert fetched is not None
        assert fetched.confidence == 0.92
        assert fetched.is_diseased is True

    def test_get_predictions_filtering(self, in_memory_db):
        create_prediction(
            db=in_memory_db,
            predicted_class="Leaf Blast",
            confidence=0.88,
            all_scores={"Leaf Blast": 0.88},
            is_diseased=True,
        )
        create_prediction(
            db=in_memory_db,
            predicted_class="Healthy",
            confidence=0.95,
            all_scores={"Healthy": 0.95},
            is_diseased=False,
        )

        all_preds = get_predictions(in_memory_db)
        assert len(all_preds) == 2

        healthy_only = get_predictions(in_memory_db, class_filter="Healthy")
        assert len(healthy_only) == 1
        assert healthy_only[0].predicted_class == "Healthy"

        high_conf = get_predictions(in_memory_db, min_confidence=0.90)
        assert len(high_conf) == 1
        assert high_conf[0].confidence == 0.95

    def test_delete_prediction(self, in_memory_db):
        pred = create_prediction(
            db=in_memory_db,
            predicted_class="Brown Spot",
            confidence=0.75,
            all_scores={"Brown Spot": 0.75},
            is_diseased=True,
        )
        deleted = delete_prediction(in_memory_db, pred.id)
        assert deleted is True

        not_found = get_prediction_by_id(in_memory_db, pred.id)
        assert not_found is None

    def test_statistics(self, in_memory_db):
        create_prediction(
            db=in_memory_db,
            predicted_class="Leaf Blast",
            confidence=0.80,
            all_scores={"Leaf Blast": 0.80},
            is_diseased=True,
            inference_time_ms=10.0,
        )
        create_prediction(
            db=in_memory_db,
            predicted_class="Healthy",
            confidence=0.90,
            all_scores={"Healthy": 0.90},
            is_diseased=False,
            inference_time_ms=20.0,
        )

        stats = get_statistics(in_memory_db)
        assert stats["total_predictions"] == 2
        assert stats["disease_counts"]["Leaf Blast"] == 1
        assert stats["disease_counts"]["Healthy"] == 1
        assert stats["avg_confidence"] == pytest.approx(0.85, abs=1e-3)
        assert stats["avg_latency_ms"] == pytest.approx(15.0, abs=1e-1)
