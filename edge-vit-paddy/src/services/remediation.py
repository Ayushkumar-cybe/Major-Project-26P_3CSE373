"""
src/services/remediation.py
---------------------------
Knowledge base and decision engine for paddy crop disease remediation.

Provides:
  - Disease descriptions and symptoms
  - Recommended chemical fungicides and organic treatments
  - Agronomic and cultural management guidelines
  - Dynamic severity estimation based on model confidence
"""

from __future__ import annotations

from typing import Any, Dict, List


REMEDIATION_KB: Dict[str, Dict[str, Any]] = {
    "Leaf Blast": {
        "pathogen": "Magnaporthe oryzae (Fungus)",
        "symptoms": [
            "Spindle-shaped or elliptical lesions with grayish-white centers and brownish borders",
            "Lesions enlarge and coalesce, causing complete withering of leaves",
            "Severe infection leads to blasted or burnt appearance of the field",
        ],
        "chemical_control": [
            "Spray Tricyclazole 75% WP @ 0.6 g/L or Isoprothiolane 40% EC @ 1.5 mL/L",
            "Alternative: Kasugamycin 3% SL @ 2.0 mL/L or Carbendazim 50% WP @ 1.0 g/L",
            "Ensure thorough coverage of upper and lower leaf surfaces",
        ],
        "organic_control": [
            "Foliar spray of Pseudomonas fluorescens @ 10 g/L at early signs",
            "Apply neem seed kernel extract (NSKE 5%) or botanicals like Aegle marmelos leaf extract",
        ],
        "cultural_practices": [
            "Avoid excessive use of Nitrogen fertilizers; split N into 3-4 top dressings",
            "Maintain intermittent irrigation; avoid continuous stagnant ponding",
            "Use blast-resistant or tolerant cultivars (e.g., IR64, Samba Mahsuri, Tetep)",
            "Burn or bury infected crop residues after harvest to reduce primary inoculum",
        ],
        "monitoring_frequency": "Every 3-4 days during cloudy/humid weather",
    },
    "Brown Spot": {
        "pathogen": "Bipolaris oryzae / Cochliobolus miyabeanus (Fungus)",
        "symptoms": [
            "Small circular to oval brown spots with dark brown margins and yellow haloes",
            "Spots spread across leaf blades and glumes, reducing photosynthetic area",
            "Seeds develop blackish discoloration and low germination rate",
        ],
        "chemical_control": [
            "Foliar spray with Mancozeb 75% WP @ 2.0 g/L or Iprodione 50% WP @ 1.0 g/L",
            "Alternative: Propiconazole 25% EC @ 1.0 mL/L or Hexaconazole 5% EC @ 2.0 mL/L",
            "Seed treatment with Thiram 75% WP @ 2.5 g/kg seed before sowing",
        ],
        "organic_control": [
            "Seed soak in Trichoderma harzianum formulation @ 10 g/kg seed",
            "Foliar spray of neem cake aqueous extract (5%)",
        ],
        "cultural_practices": [
            "Correct soil nutrient deficiencies: ensure balanced Potassium (K) and Silicon (Si) supply",
            "Avoid soil moisture stress and dry spells during tillering to panicle initiation",
            "Apply farmyard manure (FYM) or vermicompost to enhance soil microbial health",
            "Opt for well-drained soils and test soil pH regularly",
        ],
        "monitoring_frequency": "Weekly field inspection",
    },
    "Healthy": {
        "pathogen": "None detected",
        "symptoms": [
            "Leaves exhibit uniform deep green coloration without necrotic spots or lesions",
            "Normal turgidity and vigorous canopy structure",
        ],
        "chemical_control": [
            "No chemical intervention required",
            "Maintain preventive crop schedule",
        ],
        "organic_control": [
            "Prophylactic application of bio-stimulants or bio-fertilizers (Azospirillum, PSB)",
        ],
        "cultural_practices": [
            "Maintain recommended plant spacing and water depth (2-5 cm during vegetative stage)",
            "Follow balanced fertilizer schedule based on soil health card (NPK ratio 4:2:1)",
            "Scout weekly for early insect pest and weed incidence",
        ],
        "monitoring_frequency": "Weekly routine surveillance",
    },
    # Phase B Extension Stubs
    "Sheath Blight": {
        "pathogen": "Rhizoctonia solani (Fungus)",
        "symptoms": [
            "Greenish-gray, oval or irregular lesions on leaf sheaths near water line",
        ],
        "chemical_control": [
            "Validamycin 3% L @ 2.5 mL/L or Hexaconazole 5% EC @ 2.0 mL/L",
        ],
        "organic_control": [
            "Pseudomonas fluorescens soil and foliar application",
        ],
        "cultural_practices": [
            "Reduce plant density and avoid excess nitrogen fertilization",
        ],
        "monitoring_frequency": "Weekly scouting near water level",
    },
}


def get_remediation_guide(
    predicted_class: str,
    confidence: float,
) -> Dict[str, Any]:
    """
    Retrieve customized remediation action plan based on disease and confidence score.

    Parameters
    ----------
    predicted_class : str
        Name of disease ("Leaf Blast", "Brown Spot", "Healthy", etc.)
    confidence : float
        Model probability in [0.0, 1.0]

    Returns
    -------
    dict containing severity level, actions, cultural controls, and alert status.
    """
    class_info = REMEDIATION_KB.get(
        predicted_class,
        {
            "pathogen": "Unknown",
            "symptoms": ["Consult local agricultural extension specialist"],
            "chemical_control": ["No specific recommendation available"],
            "organic_control": ["General bio-control"],
            "cultural_practices": ["Maintain clean cultivation"],
            "monitoring_frequency": "Immediate professional inspection",
        },
    )

    # Determine severity based on disease and confidence
    if predicted_class == "Healthy":
        severity = "Normal"
        priority = "Low"
        alert_message = "Crops appear healthy. Maintain standard preventive care."
    else:
        if confidence >= 0.85:
            severity = "High"
            priority = "Urgent"
            alert_message = f"Critical confirmation: High-confidence detection of {predicted_class}. Immediate management recommended."
        elif confidence >= 0.65:
            severity = "Medium"
            priority = "Moderate"
            alert_message = f"Moderate confidence of {predicted_class}. Inspect fields closely before applying curative sprays."
        else:
            severity = "Low"
            priority = "Advisory"
            alert_message = f"Possible early symptoms of {predicted_class}. Re-sample leaves and monitor progression."

    return {
        "disease": predicted_class,
        "confidence": round(confidence, 4),
        "severity": severity,
        "priority": priority,
        "alert_message": alert_message,
        "pathogen": class_info.get("pathogen", ""),
        "symptoms": class_info.get("symptoms", []),
        "chemical_control": class_info.get("chemical_control", []),
        "organic_control": class_info.get("organic_control", []),
        "cultural_practices": class_info.get("cultural_practices", []),
        "monitoring_frequency": class_info.get("monitoring_frequency", "Weekly"),
    }
