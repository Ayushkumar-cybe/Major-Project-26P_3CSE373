"""
db/crud.py
----------
Database CRUD operations for predictions, reports, and statistics.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from datetime import datetime

from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from db.models import Prediction, Report, User

logger = logging.getLogger(__name__)


def create_prediction(
    db: Session,
    predicted_class: str,
    confidence: float,
    all_scores: Dict[str, float],
    is_diseased: bool,
    session_id: Optional[str] = None,
    image_path: Optional[str] = None,
    model_version: str = "phase_a_v1",
    detection_phase: str = "phase_a",
    inference_time_ms: Optional[float] = None,
    remediation: Optional[Dict[str, Any]] = None,
) -> Prediction:
    """Create and persist a new Prediction record."""
    pred = Prediction(
        predicted_class=predicted_class,
        confidence=confidence,
        all_scores=all_scores,
        is_diseased=is_diseased,
        session_id=session_id or None,
        image_path=image_path,
        model_version=model_version,
        detection_phase=detection_phase,
        inference_time_ms=inference_time_ms,
        remediation=remediation,
    )
    db.add(pred)
    db.flush()
    db.refresh(pred)
    return pred


def get_prediction_by_id(db: Session, prediction_id: int) -> Optional[Prediction]:
    """Retrieve a prediction by its primary key ID."""
    return db.query(Prediction).filter(Prediction.id == prediction_id).first()


def get_predictions(
    db: Session,
    skip: int = 0,
    limit: int = 100,
    class_filter: Optional[str] = None,
    min_confidence: Optional[float] = None,
) -> List[Prediction]:
    """List recent predictions with optional filtering."""
    query = db.query(Prediction)
    if class_filter:
        query = query.filter(Prediction.predicted_class == class_filter)
    if min_confidence is not None:
        query = query.filter(Prediction.confidence >= min_confidence)
    return query.order_by(desc(Prediction.created_at)).offset(skip).limit(limit).all()


def get_predictions_by_session(db: Session, session_id: str) -> List[Prediction]:
    """Retrieve all predictions belonging to a specific session."""
    return (
        db.query(Prediction)
        .filter(Prediction.session_id == session_id)
        .order_by(desc(Prediction.created_at))
        .all()
    )


def delete_prediction(db: Session, prediction_id: int) -> bool:
    """Delete a prediction by ID. Returns True if deleted, False if not found."""
    pred = db.query(Prediction).filter(Prediction.id == prediction_id).first()
    if pred:
        db.delete(pred)
        db.flush()
        return True
    return False


def get_statistics(db: Session) -> Dict[str, Any]:
    """Compute aggregate statistics over all predictions."""
    total = db.query(func.count(Prediction.id)).scalar() or 0
    if total == 0:
        return {
            "total_predictions": 0,
            "disease_counts": {},
            "avg_confidence": 0.0,
            "avg_latency_ms": 0.0,
        }

    # Counts per class
    counts_query = (
        db.query(Prediction.predicted_class, func.count(Prediction.id))
        .group_by(Prediction.predicted_class)
        .all()
    )
    disease_counts = {row[0]: row[1] for row in counts_query}

    avg_conf = db.query(func.avg(Prediction.confidence)).scalar() or 0.0
    avg_lat = db.query(func.avg(Prediction.inference_time_ms)).scalar() or 0.0

    return {
        "total_predictions": total,
        "disease_counts": disease_counts,
        "avg_confidence": round(float(avg_conf), 4),
        "avg_latency_ms": round(float(avg_lat), 2),
    }


def create_report(
    db: Session,
    report_json: Dict[str, Any],
    session_id: Optional[str] = None,
    title: str = "Diagnostic Report",
) -> Report:
    """Persist an aggregated summary report."""
    rep = Report(
        session_id=session_id,
        title=title,
        report_json=report_json,
    )
    db.add(rep)
    db.flush()
    db.refresh(rep)
    return rep


def get_reports(db: Session, limit: int = 50) -> List[Report]:
    """Retrieve past generated reports."""
    return db.query(Report).order_by(desc(Report.generated_at)).limit(limit).all()
