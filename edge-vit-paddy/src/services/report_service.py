"""
src/services/report_service.py
------------------------------
Report generation service for diagnostic sessions and historical analytics.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from db.database import get_db
from db.crud import get_predictions_by_session, get_statistics, create_report

logger = logging.getLogger(__name__)


class ReportService:
    """
    Produces diagnostic summaries and batch export reports.
    """

    @staticmethod
    def generate_session_report(session_id: str, title: Optional[str] = None) -> Dict[str, Any]:
        """
        Aggregate all predictions for a session and create a persistent report record.
        """
        with get_db() as db:
            predictions = get_predictions_by_session(db, session_id)
            if not predictions:
                return {
                    "session_id": session_id,
                    "total_samples": 0,
                    "message": "No predictions found for this session.",
                }

            total_samples = len(predictions)
            disease_counts: Dict[str, int] = {}
            confidences: List[float] = []
            latencies: List[float] = []
            diseased_count = 0

            for p in predictions:
                cls_name = p.predicted_class
                disease_counts[cls_name] = disease_counts.get(cls_name, 0) + 1
                confidences.append(p.confidence)
                if p.inference_time_ms is not None:
                    latencies.append(p.inference_time_ms)
                if p.is_diseased:
                    diseased_count += 1

            avg_conf = sum(confidences) / total_samples if confidences else 0.0
            avg_lat = sum(latencies) / len(latencies) if latencies else 0.0

            report_data = {
                "session_id": session_id,
                "generated_at": datetime.utcnow().isoformat(),
                "total_samples": total_samples,
                "diseased_count": diseased_count,
                "healthy_count": total_samples - diseased_count,
                "disease_distribution": disease_counts,
                "average_confidence": round(avg_conf, 4),
                "average_latency_ms": round(avg_lat, 2),
                "items": [p.to_dict() for p in predictions],
            }

            report_title = title or f"Session Diagnostic Report: {session_id[:8]}"
            report_rec = create_report(db, report_json=report_data, session_id=session_id, title=report_title)
            report_data["report_id"] = report_rec.id

            return report_data

    @staticmethod
    def generate_global_analytics() -> Dict[str, Any]:
        """
        Compute high-level analytics across all recorded diagnoses.
        """
        with get_db() as db:
            stats = get_statistics(db)
            return {
                "generated_at": datetime.utcnow().isoformat(),
                **stats,
            }
