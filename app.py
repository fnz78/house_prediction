"""
House Rent Prediction System — Streamlit Web Application.

Uses the pre-trained Kaggle Linear Regression pipeline saved as
`house_rent_model.pkl` (TransformedTargetRegressor with log1p/expm1 target
scaling) to estimate monthly house rent in Indian Rupees (INR).

This app performs inference only. It never retrains or modifies the model.
"""

from __future__ import annotations

import base64
import html
import math
import threading
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

try:
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


# ---------------------------------------------------------------------------
# Paths & Model Contract (exact feature names and order from Kaggle notebook)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_rent_model.pkl"
DATASET_PATH = BASE_DIR / "House_Rent_Dataset.csv"
LOGO_PATH = BASE_DIR / "assets" / "logo.png"

FEATURE_COLUMNS: list[str] = [
    "BHK",
    "Size",
    "Bathroom",
    "Floor_Number",
    "Total_Floors",
    "City",
    "Area Type",
    "Furnishing Status",
    "Tenant Preferred",
]

CITIES: list[str] = [
    "Mumbai",
    "Chennai",
    "Bangalore",
    "Hyderabad",
    "Delhi",
    "Kolkata",
]

AREA_TYPES: list[str] = [
    "Super Area",
    "Carpet Area",
    "Built Area",
]

FURNISHING_STATUSES: list[str] = [
    "Furnished",
    "Semi-Furnished",
    "Unfurnished",
]

TENANT_PREFERENCES: list[str] = [
    "Bachelors",
    "Family",
    "Bachelors/Family",
]

FLOOR_SPECIAL_LABELS: dict[int, str] = {
    -2: "Lower Basement",
    -1: "Upper Basement",
    0: "Ground Floor",
}

# Thread-safety lock for temporary read-only sklearn unpickling compatibility shim
_UNPICKLE_LOCK = threading.Lock()

# Verified evaluation metrics from the executed Kaggle notebook
# (Cell 13: 80/20 split, random_state=42, test n=950; cross-checked directly
# against house_rent_model.pkl on House_Rent_Dataset.csv).
VERIFIED_METRICS: dict[str, str] = {
    "r2": "0.7421",
    "mae": "₹11,928.81",
    "rmse": "₹32,060.40",
}

MODEL_TRAINING_SKLEARN_VERSION = "1.6.1"


# ---------------------------------------------------------------------------
# Formatting Helpers
# ---------------------------------------------------------------------------
def format_inr(amount: float, decimals: int = 2) -> str:
    """Format a numeric amount using Indian numbering (lakhs/crores) with ₹."""
    if not math.isfinite(amount):
        return "₹0.00" if decimals > 0 else "₹0"

    is_negative = amount < 0
    value = abs(float(amount))

    formatted = f"{value:.{decimals}f}"
    if decimals > 0:
        int_part, dec_part = formatted.split(".")
    else:
        int_part, dec_part = formatted, ""

    if len(int_part) > 3:
        last_three = int_part[-3:]
        remaining = int_part[:-3]
        groups = []
        while len(remaining) > 2:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]
        if remaining:
            groups.insert(0, remaining)
        grouped = ",".join(groups) + "," + last_three
    else:
        grouped = int_part

    # Prevent displaying negative zero such as "-₹0.00" after rounding
    sign = "-" if is_negative and float(formatted) != 0 else ""
    if decimals > 0:
        return f"{sign}₹{grouped}.{dec_part}"
    return f"{sign}₹{grouped}"


def format_floor_label(floor_number: int, total_floors: int) -> str:
    """Return a human-readable floor description matching notebook encoding."""
    if floor_number in FLOOR_SPECIAL_LABELS:
        return f"{FLOOR_SPECIAL_LABELS[floor_number]} ({floor_number} of {total_floors})"
    return f"Floor {floor_number} of {total_floors}"


def load_logo_base64(path: Path) -> str | None:
    """Read logo image as base64 string for crisp inline HTML header display."""
    if not path.is_file():
        return None
    try:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError:
        return None


# ---------------------------------------------------------------------------
# Model Loading (read-only compatibility support for sklearn >= 1.8)
# ---------------------------------------------------------------------------
def _apply_read_only_sklearn_compat(model: Any) -> None:
    """
    Patch missing internal attributes in memory only when loading a
    scikit-learn 1.6.1 pickle under scikit-learn 1.8+.
    Does NOT modify the `.pkl` file on disk or alter learned coefficients.
    """
    regressor = getattr(model, "regressor_", None)
    named_steps = getattr(regressor, "named_steps", None)
    if not isinstance(named_steps, dict):
        return

    preprocessor = named_steps.get("preprocessing")
    named_transformers = getattr(preprocessor, "named_transformers_", None)
    if not isinstance(named_transformers, dict):
        return

    for transformer in named_transformers.values():
        steps = getattr(transformer, "named_steps", None)
        if not isinstance(steps, dict):
            continue
        imputer = steps.get("imputer")
        if imputer is not None and not hasattr(imputer, "_fill_dtype") and hasattr(imputer, "_fit_dtype"):
            imputer._fill_dtype = imputer._fit_dtype


def load_trained_model(model_path: Path = MODEL_PATH) -> tuple[Any, list[str], str]:
    """
    Load the pre-trained joblib model from disk without modifying it.

    Returns
    -------
    (model, expected_features, version_note)
        The loaded estimator, its verified input feature column order, and
        a short runtime compatibility status message.
    """
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model file not found at '{model_path}'. "
            "Ensure 'house_rent_model.pkl' is placed in the project root directory."
        )

    # Read-only compatibility class for scikit-learn 1.6.x pickles opened in 1.8+
    import sklearn.compose._column_transformer as ct_module

    with _UNPICKLE_LOCK:
        added_remainder_shim = False
        if not hasattr(ct_module, "_RemainderColsList"):
            class _RemainderColsList(list):
                """Compatibility shim for unpickling sklearn 1.6 ColumnTransformer."""

            ct_module._RemainderColsList = _RemainderColsList
            added_remainder_shim = True

        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", InconsistentVersionWarning)
                model = joblib.load(model_path)
                version_mismatch = any(
                    issubclass(w.category, InconsistentVersionWarning) for w in caught
                )
        finally:
            if added_remainder_shim and hasattr(ct_module, "_RemainderColsList"):
                # Keep clean module state after unpickling.
                delattr(ct_module, "_RemainderColsList")

    _apply_read_only_sklearn_compat(model)

    if not hasattr(model, "predict"):
        raise TypeError("Loaded artifact does not expose a '.predict()' method.")

    expected_features = list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
    if expected_features != FEATURE_COLUMNS:
        raise ValueError(
            "Model feature mismatch detected. "
            f"Expected {FEATURE_COLUMNS}, but model expects {expected_features}."
        )

    model_version_note = (
        f"Loaded in compatibility mode (trained with scikit-learn {MODEL_TRAINING_SKLEARN_VERSION})."
        if version_mismatch
        else f"Native scikit-learn {MODEL_TRAINING_SKLEARN_VERSION} runtime."
    )
    return model, expected_features, model_version_note


@st.cache_resource(show_spinner="Loading pre-trained model...")
def get_cached_model() -> tuple[Any, list[str], str]:
    """Streamlit-cached wrapper around `load_trained_model`."""
    return load_trained_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_reference_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame | None:
    """Optionally load House_Rent_Dataset.csv for market context visualizations."""
    if not dataset_path.is_file():
        return None
    try:
        df = pd.read_csv(dataset_path)
        required_cols = {"City", "BHK", "Rent", "Size", "Furnishing Status"}
        if not required_cols.issubset(df.columns):
            return None
        clean = df.copy()
        clean["Rent"] = pd.to_numeric(clean["Rent"], errors="coerce")
        clean["BHK"] = pd.to_numeric(clean["BHK"], errors="coerce")
        clean = clean.dropna(subset=["City", "Rent", "BHK"])
        clean = clean[clean["Rent"] > 0]
        return clean if not clean.empty else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Input Validation & Prediction Pipeline
# ---------------------------------------------------------------------------
def validate_inputs(
    bhk: Any,
    size: Any,
    bathroom: Any,
    floor_number: Any,
    total_floors: Any,
    city: str,
    area_type: str,
    furnishing_status: str,
    tenant_preferred: str,
) -> tuple[list[str], list[str]]:
    """
    Validate all user inputs against model constraints and dataset semantics.

    Returns
    -------
    (errors, warnings)
        `errors` block prediction; `warnings` are informative advisories.
    """
    errors: list[str] = []
    advisories: list[str] = []

    parsed: dict[str, float] = {}
    numeric_checks = [
        ("BHK", bhk),
        ("Property Size", size),
        ("Number of Bathrooms", bathroom),
        ("Floor Number", floor_number),
        ("Total Floors", total_floors),
    ]
    for label, value in numeric_checks:
        if value is None or isinstance(value, bool):
            errors.append(f"{label} must be a valid number.")
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")
            continue
        if not math.isfinite(num):
            errors.append(f"{label} must be finite (not NaN or infinity).")
            continue
        parsed[label] = num

    if not errors:
        bhk_num = parsed["BHK"]
        size_val = parsed["Property Size"]
        bath_num = parsed["Number of Bathrooms"]
        floor_num = parsed["Floor Number"]
        total_num = parsed["Total Floors"]

        if not bhk_num.is_integer():
            errors.append("BHK must be a whole number.")
        elif int(bhk_num) < 1:
            errors.append("BHK must be at least 1.")

        if size_val <= 0:
            errors.append("Property Size must be greater than 0 sq. ft.")

        if not bath_num.is_integer():
            errors.append("Number of Bathrooms must be a whole number.")
        elif int(bath_num) < 1:
            errors.append("Number of Bathrooms must be at least 1.")

        if not total_num.is_integer():
            errors.append("Total Floors must be a whole number.")
        elif int(total_num) < 1:
            errors.append("Total Floors must be at least 1.")

        if not floor_num.is_integer():
            errors.append("Floor Number must be a whole number.")
        elif int(floor_num) < -2:
            errors.append(
                "Floor Number cannot be lower than -2 "
                "(use -2 for Lower Basement, -1 for Upper Basement, 0 for Ground Floor)."
            )

        if (
            floor_num.is_integer()
            and total_num.is_integer()
            and int(total_num) >= 1
            and int(floor_num) > int(total_num)
        ):
            errors.append(
                f"Floor Number ({int(floor_num)}) cannot exceed Total Floors ({int(total_num)})."
            )

        # Helpful non-blocking out-of-range advisories grounded in training data
        if not errors:
            bhk_val = int(bhk_num)
            bath_val = int(bath_num)
            total_val = int(total_num)

            if bhk_val > 6:
                advisories.append(
                    "The training dataset covers 1–6 BHK properties; higher values extrapolate beyond observed listings."
                )
            if size_val < 100 or size_val > 8000:
                advisories.append(
                    "Property sizes in the dataset mostly range from 100 to 8,000 sq. ft.; extreme sizes may yield less reliable estimates."
                )
            if bath_val > 10:
                advisories.append(
                    "The training dataset contains at most 10 bathrooms; this value extrapolates beyond training records."
                )
            if bath_val > bhk_val + 3:
                advisories.append(
                    "The number of bathrooms is unusually high relative to BHK. Double-check the entry if unintended."
                )
            if total_val > 89:
                advisories.append(
                    "Buildings in the training dataset reach up to 89 floors; higher values extrapolate beyond observed listings."
                )

    if city not in CITIES:
        errors.append(f"Unsupported City '{city}'. Choose one of: {', '.join(CITIES)}.")
    if area_type not in AREA_TYPES:
        errors.append(f"Unsupported Area Type '{area_type}'. Choose one of: {', '.join(AREA_TYPES)}.")
    if furnishing_status not in FURNISHING_STATUSES:
        errors.append(
            f"Unsupported Furnishing Status '{furnishing_status}'. "
            f"Choose one of: {', '.join(FURNISHING_STATUSES)}."
        )
    if tenant_preferred not in TENANT_PREFERENCES:
        errors.append(
            f"Unsupported Tenant Preferred '{tenant_preferred}'. "
            f"Choose one of: {', '.join(TENANT_PREFERENCES)}."
        )

    if area_type == "Built Area":
        advisories.append(
            "Only 2 of 4,746 records in the training dataset use 'Built Area'; treat this estimate with extra caution."
        )

    return errors, advisories


def build_input_dataframe(
    bhk: int,
    size: float,
    bathroom: int,
    floor_number: int,
    total_floors: int,
    city: str,
    area_type: str,
    furnishing_status: str,
    tenant_preferred: str,
) -> pd.DataFrame:
    """Build a single-row DataFrame with exact model feature names and order."""
    row = {
        "BHK": int(bhk),
        "Size": float(size),
        "Bathroom": int(bathroom),
        "Floor_Number": int(floor_number),
        "Total_Floors": int(total_floors),
        "City": str(city),
        "Area Type": str(area_type),
        "Furnishing Status": str(furnishing_status),
        "Tenant Preferred": str(tenant_preferred),
    }
    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_rent(model: Any, input_df: pd.DataFrame) -> tuple[float, float]:
    """
    Run inference on the pre-trained model.

    Returns
    -------
    (displayed_rent, raw_rent)
        `displayed_rent` is clamped at >= 0 to prevent negative displayed rent.
    """
    if list(input_df.columns) != FEATURE_COLUMNS:
        raise ValueError(
            f"Input columns {list(input_df.columns)} do not match required {FEATURE_COLUMNS}."
        )
    if len(input_df) != 1:
        raise ValueError(f"Expected exactly 1 input row for prediction, got {len(input_df)}.")
    preds = np.asarray(model.predict(input_df)).reshape(-1)
    if preds.size != 1:
        raise ValueError(f"Expected a single prediction value, received {preds.size} values.")
    raw_value = float(preds[0])
    if not math.isfinite(raw_value):
        raise ValueError("Model returned a non-finite prediction.")
    displayed_value = max(0.0, raw_value)
    return displayed_value, raw_value


# ---------------------------------------------------------------------------
# Visualization Helpers (Optional Plotly charts grounded in real dataset)
# ---------------------------------------------------------------------------
def build_city_comparison_chart(
    df: pd.DataFrame,
    selected_city: str,
    selected_bhk: int,
    predicted_rent: float,
) -> go.Figure:
    """Compare predicted rent against actual median & IQR rent for the city."""
    city_df = df[df["City"] == selected_city]
    bhk_df = city_df[city_df["BHK"] == selected_bhk]

    categories = [f"{selected_city} — All Listings"]
    q25_vals = [float(city_df["Rent"].quantile(0.25))]
    med_vals = [float(city_df["Rent"].median())]
    q75_vals = [float(city_df["Rent"].quantile(0.75))]

    if len(bhk_df) >= 5:
        categories.append(f"{selected_city} — {selected_bhk} BHK")
        q25_vals.append(float(bhk_df["Rent"].quantile(0.25)))
        med_vals.append(float(bhk_df["Rent"].median()))
        q75_vals.append(float(bhk_df["Rent"].quantile(0.75)))

    categories.append("Your Predicted Rent")
    q25_vals.append(predicted_rent)
    med_vals.append(predicted_rent)
    q75_vals.append(predicted_rent)

    colors = ["#94A3B8", "#64748B", "#2563EB"] if len(categories) == 3 else ["#94A3B8", "#2563EB"]

    fig = go.Figure()
    # IQR whiskers for dataset bars (not for predicted rent)
    error_upper = [q75 - med for q75, med in zip(q75_vals[:-1], med_vals[:-1])] + [0]
    error_lower = [med - q25 for q25, med in zip(q25_vals[:-1], med_vals[:-1])] + [0]

    fig.add_trace(
        go.Bar(
            x=categories,
            y=med_vals,
            marker_color=colors,
            marker_line_width=0,
            width=0.52,
            text=[format_inr(v, decimals=0) for v in med_vals],
            textposition="outside",
            textfont=dict(color="#0F172A", size=12),
            error_y=dict(
                type="data",
                symmetric=False,
                array=error_upper,
                arrayminus=error_lower,
                color="#475569",
                thickness=1.6,
                width=6,
            ),
            hovertemplate="<b>%{x}</b><br>Value: ₹%{y:,.0f}<extra></extra>",
        )
    )

    max_y = max(max(q75_vals), predicted_rent) * 1.24 if q75_vals else predicted_rent * 1.3
    fig.update_layout(
        title=dict(
            text="Predicted Rent vs. Historical Dataset Median (with 25th–75th Percentile Range)",
            font=dict(size=14, color="#0F172A", family="Inter, sans-serif"),
            x=0,
        ),
        yaxis=dict(
            title="Monthly Rent (INR)",
            gridcolor="#E2E8F0",
            zeroline=False,
            tickprefix="₹",
            range=[0, max(max_y, 1000)],
            tickfont=dict(color="#475569", size=11),
            title_font=dict(color="#334155", size=12),
        ),
        xaxis=dict(
            tickfont=dict(color="#0F172A", size=12),
            linecolor="#E2E8F0",
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=16, r=16, t=48, b=16),
        height=320,
        showlegend=False,
    )
    return fig


def build_all_cities_median_chart(df: pd.DataFrame) -> go.Figure:
    """Plot actual median rent by city across the 4,746-record dataset."""
    city_median = df.groupby("City")["Rent"].median().sort_values(ascending=True)
    if city_median.empty:
        return go.Figure()
    bar_colors = [
        "#2563EB" if city == city_median.index[-1] else "#93C5FD"
        for city in city_median.index
    ]

    fig = go.Figure(
        go.Bar(
            x=city_median.values,
            y=city_median.index,
            orientation="h",
            marker_color=bar_colors,
            text=[format_inr(float(v), decimals=0) for v in city_median.values],
            textposition="outside",
            textfont=dict(color="#0F172A", size=11),
            hovertemplate="<b>%{y}</b><br>Median Rent: ₹%{x:,.0f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text="Historical Median Monthly Rent by City",
            font=dict(size=14, color="#0F172A", family="Inter, sans-serif"),
            x=0,
        ),
        xaxis=dict(
            title="Median Monthly Rent (INR)",
            gridcolor="#E2E8F0",
            tickprefix="₹",
            range=[0, float(city_median.max()) * 1.25],
            tickfont=dict(color="#475569", size=11),
            title_font=dict(color="#334155", size=12),
        ),
        yaxis=dict(
            tickfont=dict(color="#0F172A", size=12),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        margin=dict(l=12, r=20, t=44, b=16),
        height=290,
    )
    return fig


# ---------------------------------------------------------------------------
# Styling & UI Components
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply clean, minimal, executive dashboard styling."""
    st.markdown(
        """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }

    /* Tight, balanced page container */
    .block-container {
        max-width: 1120px;
        padding-top: 2rem;
        padding-bottom: 3rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
    }

    /* Hide default Streamlit deploy chrome clutter */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.85);
        backdrop-filter: blur(8px);
    }

    /* Header hero card */
    .hero-card {
        background: linear-gradient(135deg, #FFFFFF 0%, #F1F5F9 100%);
        border: 1px solid #E2E8F0;
        border-radius: 18px;
        padding: 1.75rem 2rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 8px 24px rgba(15, 23, 42, 0.03);
        display: flex;
        align-items: center;
        gap: 1.35rem;
    }
    .hero-logo {
        width: 68px;
        height: 68px;
        border-radius: 16px;
        flex-shrink: 0;
        box-shadow: 0 6px 16px rgba(15, 23, 42, 0.14);
    }
    .hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #2563EB;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.025em;
        line-height: 1.2;
        margin: 0 0 0.35rem 0;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #475569;
        margin: 0;
        line-height: 1.5;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.85rem;
    }
    .meta-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.26rem 0.7rem;
        border-radius: 999px;
    }
    .meta-pill.neutral {
        background: #FFFFFF;
        color: #334155;
        border: 1px solid #E2E8F0;
    }

    /* Section headings */
    .section-heading {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.015em;
        margin: 0.25rem 0 0.15rem 0;
    }
    .section-caption {
        font-size: 0.86rem;
        color: #64748B;
        margin: 0 0 0.9rem 0;
    }

    /* Clean white card wrappers */
    .soft-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        margin-bottom: 1rem;
    }

    /* Form card styling */
    div[data-testid="stForm"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.5rem 1.6rem 1.35rem 1.6rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }

    /* Native Streamlit bordered container cards (wraps charts & tables cleanly) */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0 !important;
        border-radius: 16px !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }

    /* Input labels */
    label[data-testid="stWidgetLabel"] p {
        font-size: 0.83rem !important;
        font-weight: 600 !important;
        color: #1E293B !important;
    }

    /* Primary button */
    div.stButton > button[kind="primary"],
    div[data-testid="stFormSubmitButton"] > button {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0.65rem 1.5rem;
        transition: all 0.15s ease;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.24);
    }
    div.stButton > button[kind="primary"]:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background: linear-gradient(135deg, #1D4ED8 0%, #1E40AF 100%);
        box-shadow: 0 6px 16px rgba(37, 99, 235, 0.32);
        transform: translateY(-1px);
    }

    /* Prediction result spotlight card */
    .result-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        color: #FFFFFF;
        border-radius: 18px;
        padding: 1.85rem 2rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.16);
        margin-bottom: 1.1rem;
        position: relative;
        overflow: hidden;
    }
    .result-card::after {
        content: "";
        position: absolute;
        top: -60px;
        right: -60px;
        width: 210px;
        height: 210px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(59, 130, 246, 0.26) 0%, rgba(59, 130, 246, 0) 70%);
        pointer-events: none;
    }
    .result-label {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #93C5FD;
        margin-bottom: 0.45rem;
    }
    .result-amount {
        font-size: 2.65rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        line-height: 1.1;
        color: #FFFFFF;
        margin: 0;
    }
    .result-period {
        font-size: 0.95rem;
        font-weight: 500;
        color: #CBD5E1;
        margin-left: 0.35rem;
    }
    .result-submetrics {
        display: flex;
        flex-wrap: wrap;
        gap: 2rem;
        margin-top: 1.15rem;
        padding-top: 1.1rem;
        border-top: 1px solid rgba(148, 163, 184, 0.22);
    }
    .submetric-title {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #94A3B8;
        margin-bottom: 0.15rem;
    }
    .submetric-value {
        font-size: 1.05rem;
        font-weight: 700;
        color: #F8FAFC;
    }

    /* Property summary grid */
    .summary-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        margin-top: 0.6rem;
    }
    .summary-item {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
    }
    .summary-key {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.2rem;
    }
    .summary-val {
        font-size: 0.94rem;
        font-weight: 700;
        color: #0F172A;
    }

    /* Metric KPI tiles */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
    }
    .kpi-card.accent {
        border-top: 3px solid #2563EB;
    }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.5rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0.2rem 0 0.15rem 0;
        letter-spacing: -0.02em;
    }
    .kpi-note {
        font-size: 0.76rem;
        color: #64748B;
    }

    /* Workflow steps */
    .workflow-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.8rem;
        margin-top: 0.65rem;
    }
    .workflow-step {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.1rem;
    }
    .step-badge {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.16rem 0.52rem;
        border-radius: 6px;
        margin-bottom: 0.45rem;
    }
    .step-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .step-desc {
        font-size: 0.82rem;
        color: #475569;
        line-height: 1.45;
    }

    /* Disclaimer box */
    .disclaimer-box {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: #78350F;
        font-size: 0.86rem;
        line-height: 1.55;
        margin-top: 1rem;
    }

    /* Footer */
    .app-footer {
        text-align: center;
        color: #94A3B8;
        font-size: 0.78rem;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }

    /* Placeholder state before first prediction */
    .placeholder-card {
        background: #FFFFFF;
        border: 1px dashed #CBD5E1;
        border-radius: 16px;
        padding: 1.65rem 1.5rem;
        text-align: center;
        color: #64748B;
        font-size: 0.92rem;
    }
    .placeholder-title {
        font-size: 1rem;
        font-weight: 700;
        color: #334155;
        margin-bottom: 0.25rem;
    }

    /* Responsive adjustments */
    @media (max-width: 1024px) {
        .workflow-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    @media (max-width: 768px) {
        .hero-card {
            flex-direction: column;
            align-items: flex-start;
            padding: 1.25rem;
        }
        .result-amount {
            font-size: 2rem;
        }
        .summary-grid,
        .kpi-grid,
        .workflow-grid {
            grid-template-columns: 1fr;
        }
    }
</style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    """Section A: Header with logo, title, and concise project metadata."""
    logo_b64 = load_logo_base64(LOGO_PATH)
    logo_html = (
        f'<img src="data:image/png;base64,{logo_b64}" class="hero-logo" alt="House Rent Prediction logo">'
        if logo_b64
        else ""
    )
    st.markdown(
        f"""
<div class="hero-card">
    {logo_html}
    <div>
        <div class="hero-eyebrow">Machine Learning Valuation App</div>
        <h1 class="hero-title">House Rent Prediction System</h1>
        <p class="hero-subtitle">
            Estimate monthly residential rent across six major Indian cities using a pre-trained
            Linear Regression model built on 4,746 real property listings.
        </p>
        <div class="pill-row">
            <span class="meta-pill">Linear Regression</span>
            <span class="meta-pill neutral">4,746 Records</span>
            <span class="meta-pill neutral">6 Metro Cities</span>
            <span class="meta-pill neutral">Target: Monthly Rent (INR)</span>
        </div>
    </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def render_property_form() -> tuple[bool, dict[str, Any]]:
    """Section B: Organized property input form with Predict Rent button."""
    st.markdown('<div class="section-heading">Property Details</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Enter the property characteristics below. '
        'All 9 fields match the exact features expected by the trained model.</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form", border=True):
        row1_col1, row1_col2, row1_col3 = st.columns(3)
        with row1_col1:
            city = st.selectbox(
                "City",
                options=CITIES,
                index=CITIES.index("Bangalore"),
                help="Select the city where the property is located.",
            )
        with row1_col2:
            area_type = st.selectbox(
                "Area Type",
                options=AREA_TYPES,
                index=AREA_TYPES.index("Super Area"),
                help="Measurement basis used for the listed property size.",
            )
        with row1_col3:
            furnishing_status = st.selectbox(
                "Furnishing Status",
                options=FURNISHING_STATUSES,
                index=FURNISHING_STATUSES.index("Semi-Furnished"),
                help="Current furnishing level of the rental unit.",
            )

        row2_col1, row2_col2, row2_col3 = st.columns(3)
        with row2_col1:
            bhk = st.number_input(
                "BHK",
                min_value=1,
                max_value=10,
                value=2,
                step=1,
                help="Number of bedrooms, hall, and kitchen configuration (dataset range: 1–6).",
            )
        with row2_col2:
            size = st.number_input(
                "Property Size (sq. ft.)",
                min_value=10,
                max_value=15000,
                value=1000,
                step=50,
                help="Total area in square feet (dataset range: 10–8,000 sq. ft.).",
            )
        with row2_col3:
            bathroom = st.number_input(
                "Number of Bathrooms",
                min_value=1,
                max_value=12,
                value=2,
                step=1,
                help="Total number of bathrooms in the property (dataset range: 1–10).",
            )

        row3_col1, row3_col2, row3_col3 = st.columns(3)
        with row3_col1:
            floor_number = st.number_input(
                "Floor Number",
                min_value=-2,
                max_value=100,
                value=1,
                step=1,
                help="0 = Ground Floor, -1 = Upper Basement, -2 = Lower Basement.",
            )
        with row3_col2:
            total_floors = st.number_input(
                "Total Floors",
                min_value=1,
                max_value=100,
                value=4,
                step=1,
                help="Total number of floors in the building (must be ≥ Floor Number).",
            )
        with row3_col3:
            tenant_preferred = st.selectbox(
                "Tenant Preferred",
                options=TENANT_PREFERENCES,
                index=TENANT_PREFERENCES.index("Bachelors/Family"),
                help="Preferred tenant category listed by the property owner.",
            )

        st.markdown(
            '<div style="font-size:0.76rem; color:#64748B; margin:0.15rem 0 0.75rem 0;">'
            'Floor guide: <code>-2</code> Lower Basement &nbsp;·&nbsp; '
            '<code>-1</code> Upper Basement &nbsp;·&nbsp; '
            '<code>0</code> Ground Floor &nbsp;·&nbsp; '
            '<code>1+</code> Above-ground floor number'
            '</div>',
            unsafe_allow_html=True,
        )

        btn_col, _ = st.columns([1.3, 3.7])
        with btn_col:
            submitted = st.form_submit_button("Predict Rent", width="stretch")

    values = {
        "bhk": bhk,
        "size": size,
        "bathroom": bathroom,
        "floor_number": floor_number,
        "total_floors": total_floors,
        "city": city,
        "area_type": area_type,
        "furnishing_status": furnishing_status,
        "tenant_preferred": tenant_preferred,
    }
    return submitted, values


def render_prediction_result(
    result: dict[str, Any] | None,
    reference_df: pd.DataFrame | None,
) -> None:
    """Section C: Large formatted predicted rent, summary card, and optional chart."""
    st.markdown(
        '<div class="section-heading" style="margin-top:1.4rem;">Prediction Result</div>',
        unsafe_allow_html=True,
    )

    if result is None:
        st.markdown(
            """
<div class="placeholder-card">
    <div class="placeholder-title">Ready to estimate monthly rent</div>
    Fill in the property details above and click <strong>Predict Rent</strong> to run inference with the trained model.
</div>
            """,
            unsafe_allow_html=True,
        )
        return

    pred_rent = float(result["displayed_rent"])
    raw_rent = float(result["raw_rent"])
    inputs = result["inputs"]
    annual_rent = pred_rent * 12.0
    rent_per_sqft = pred_rent / float(inputs["size"]) if float(inputs["size"]) > 0 else 0.0

    for advisory in result.get("advisories", []):
        st.warning(advisory)

    if raw_rent < 0:
        st.info(
            "The raw model output was negative for this combination and has been clamped to ₹0.00."
        )

    st.markdown(
        f"""
<div class="result-card">
    <div class="result-label">Estimated Monthly Rent</div>
    <div class="result-amount">{html.escape(format_inr(pred_rent))}<span class="result-period">/ month</span></div>
    <div class="result-submetrics">
        <div>
            <div class="submetric-title">Annual Equivalent (×12)</div>
            <div class="submetric-value">{html.escape(format_inr(annual_rent, decimals=0))} / year</div>
        </div>
        <div>
            <div class="submetric-title">Estimated Rate</div>
            <div class="submetric-value">{html.escape(format_inr(rent_per_sqft, decimals=2))} / sq. ft.</div>
        </div>
        <div>
            <div class="submetric-title">Location &amp; Config</div>
            <div class="submetric-value">{html.escape(inputs["city"])} · {int(inputs["bhk"])} BHK</div>
        </div>
    </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    size_num = float(inputs["size"])
    size_label = f"{size_num:,.0f} sq. ft." if size_num.is_integer() else f"{size_num:,.1f} sq. ft."
    floor_label = format_floor_label(int(inputs["floor_number"]), int(inputs["total_floors"]))
    summary_items = [
        ("City", inputs["city"]),
        ("Area Type", inputs["area_type"]),
        ("Furnishing Status", inputs["furnishing_status"]),
        ("BHK", f"{int(inputs['bhk'])} BHK"),
        ("Property Size", size_label),
        ("Bathrooms", f"{int(inputs['bathroom'])}"),
        ("Floor Details", floor_label),
        ("Tenant Preferred", inputs["tenant_preferred"]),
        ("Target Predicted", "Monthly Rent (INR)"),
    ]
    tiles_html = "".join(
        f'<div class="summary-item">'
        f'<div class="summary-key">{html.escape(k)}</div>'
        f'<div class="summary-val">{html.escape(str(v))}</div>'
        f'</div>'
        for k, v in summary_items
    )
    st.markdown(
        f"""
<div class="soft-card">
    <div style="font-size:0.86rem; font-weight:700; color:#0F172A; margin-bottom:0.2rem;">
        Submitted Property Summary
    </div>
    <div class="summary-grid">{tiles_html}</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # Optional Plotly market context chart (only when both Plotly and dataset exist)
    if PLOTLY_AVAILABLE and reference_df is not None:
        city_matches = reference_df[reference_df["City"] == inputs["city"]]
        if not city_matches.empty:
            with st.container(border=True):
                fig = build_city_comparison_chart(
                    df=reference_df,
                    selected_city=inputs["city"],
                    selected_bhk=int(inputs["bhk"]),
                    predicted_rent=pred_rent,
                )
                st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
                st.caption(
                    "Context compares the model's estimate against historical listings in "
                    "`House_Rent_Dataset.csv` (median bar with 25th–75th percentile whiskers)."
                )


def render_model_information(
    version_note: str,
    reference_df: pd.DataFrame | None,
) -> None:
    """Section D: Model metadata, verified notebook evaluation metrics, and schema."""
    st.markdown(
        '<div class="section-heading" style="margin-top:1.75rem;">Model Information</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-caption">Technical specifications and verified hold-out evaluation '
        'metrics from the Kaggle training notebook.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
<div class="kpi-grid">
    <div class="kpi-card accent">
        <div class="kpi-label">R² Score (Hold-out Test)</div>
        <div class="kpi-value">{VERIFIED_METRICS["r2"]}</div>
        <div class="kpi-note">Variance explained on 950 test records</div>
    </div>
    <div class="kpi-card accent">
        <div class="kpi-label">Mean Absolute Error (MAE)</div>
        <div class="kpi-value">{VERIFIED_METRICS["mae"]}</div>
        <div class="kpi-note">Average absolute difference in INR</div>
    </div>
    <div class="kpi-card accent">
        <div class="kpi-label">Root Mean Squared Error</div>
        <div class="kpi-value">{VERIFIED_METRICS["rmse"]}</div>
        <div class="kpi-note">Penalizes larger high-rent outliers</div>
    </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    info_col1, info_col2 = st.columns([1.05, 1.15])
    with info_col1:
        st.markdown(
            f"""
<div class="soft-card">
    <div style="font-size:0.9rem; font-weight:700; color:#0F172A; margin-bottom:0.65rem;">
        Training Configuration
    </div>
    <table style="width:100%; border-collapse:collapse; font-size:0.86rem;">
        <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:0.45rem 0; color:#64748B;">Algorithm</td>
            <td style="padding:0.45rem 0; color:#0F172A; font-weight:600; text-align:right;">Linear Regression</td>
        </tr>
        <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:0.45rem 0; color:#64748B;">Target Transform</td>
            <td style="padding:0.45rem 0; color:#0F172A; font-weight:600; text-align:right;">Log1p / Expm1</td>
        </tr>
        <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:0.45rem 0; color:#64748B;">Training Platform</td>
            <td style="padding:0.45rem 0; color:#0F172A; font-weight:600; text-align:right;">Kaggle</td>
        </tr>
        <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:0.45rem 0; color:#64748B;">Dataset</td>
            <td style="padding:0.45rem 0; color:#0F172A; font-weight:600; text-align:right;">House_Rent_Dataset.csv</td>
        </tr>
        <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:0.45rem 0; color:#64748B;">Dataset Size</td>
            <td style="padding:0.45rem 0; color:#0F172A; font-weight:600; text-align:right;">4,746 records</td>
        </tr>
        <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:0.45rem 0; color:#64748B;">Train / Test Split</td>
            <td style="padding:0.45rem 0; color:#0F172A; font-weight:600; text-align:right;">3,796 / 950 (80% / 20%)</td>
        </tr>
        <tr style="border-bottom:1px solid #F1F5F9;">
            <td style="padding:0.45rem 0; color:#64748B;">Artifact</td>
            <td style="padding:0.45rem 0; color:#0F172A; font-weight:600; text-align:right;"><code>house_rent_model.pkl</code></td>
        </tr>
        <tr>
            <td style="padding:0.45rem 0; color:#64748B;">Runtime Status</td>
            <td style="padding:0.45rem 0; color:#334155; font-weight:500; text-align:right;">{html.escape(version_note)}</td>
        </tr>
    </table>
</div>
            """,
            unsafe_allow_html=True,
        )

    with info_col2:
        if PLOTLY_AVAILABLE and reference_df is not None:
            with st.container(border=True):
                st.plotly_chart(
                    build_all_cities_median_chart(reference_df),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        else:
            schema_df = pd.DataFrame(
                [
                    ("BHK", "Numeric", "Median Imputer"),
                    ("Size", "Numeric", "Median Imputer"),
                    ("Bathroom", "Numeric", "Median Imputer"),
                    ("Floor_Number", "Numeric", "Median Imputer"),
                    ("Total_Floors", "Numeric", "Median Imputer"),
                    ("City", "Categorical", "Mode Imputer + One-Hot"),
                    ("Area Type", "Categorical", "Mode Imputer + One-Hot"),
                    ("Furnishing Status", "Categorical", "Mode Imputer + One-Hot"),
                    ("Tenant Preferred", "Categorical", "Mode Imputer + One-Hot"),
                ],
                columns=["Feature Name", "Type", "Preprocessing"],
            )
            with st.container(border=True):
                st.markdown(
                    '<div style="font-size:0.9rem; font-weight:700; color:#0F172A; margin-bottom:0.5rem;">'
                    'Input Feature Pipeline</div>',
                    unsafe_allow_html=True,
                )
                st.dataframe(schema_df, hide_index=True, width="stretch")

    with st.expander("View exact 9-feature model schema & preprocessing pipeline"):
        schema_df = pd.DataFrame(
            [
                ("BHK", "Numeric", "SimpleImputer(median)", "1 – 6 (dataset)"),
                ("Size", "Numeric", "SimpleImputer(median)", "10 – 8,000 sq. ft."),
                ("Bathroom", "Numeric", "SimpleImputer(median)", "1 – 10"),
                ("Floor_Number", "Numeric", "SimpleImputer(median)", "-2 to 76 (-2/-1 basements, 0 ground)"),
                ("Total_Floors", "Numeric", "SimpleImputer(median)", "1 – 89"),
                ("City", "Categorical", "SimpleImputer(mode) + OneHotEncoder", ", ".join(CITIES)),
                ("Area Type", "Categorical", "SimpleImputer(mode) + OneHotEncoder", ", ".join(AREA_TYPES)),
                ("Furnishing Status", "Categorical", "SimpleImputer(mode) + OneHotEncoder", ", ".join(FURNISHING_STATUSES)),
                ("Tenant Preferred", "Categorical", "SimpleImputer(mode) + OneHotEncoder", ", ".join(TENANT_PREFERENCES)),
            ],
            columns=["Feature Name", "Type", "Preprocessing Step", "Observed Dataset Values"],
        )
        st.dataframe(schema_df, hide_index=True, width="stretch")


def render_about_section() -> None:
    """Section E: Explain ML workflow and clear prediction disclaimer."""
    st.markdown(
        '<div class="section-heading" style="margin-top:1.6rem;">About This Project</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="section-caption">How the end-to-end machine learning workflow turns '
        'property characteristics into a monthly rent estimate.</div>',
        unsafe_allow_html=True,
    )

    steps = [
        ("01", "Data Collection", "Loaded 4,746 rental records from House_Rent_Dataset.csv covering six Indian metro cities."),
        ("02", "Cleaning & Feature Engineering", "Removed invalid entries and parsed text floor strings into numeric Floor_Number and Total_Floors."),
        ("03", "Preprocessing Pipeline", "Built a ColumnTransformer with median/mode imputers and OneHotEncoder for categorical fields."),
        ("04", "Log-Target Linear Regression", "Trained Linear Regression inside TransformedTargetRegressor (log1p / expm1) to handle skewed rents."),
        ("05", "Model Evaluation", "Evaluated on a 20% hold-out test split (n = 950): R² = 0.7421, MAE = ₹11,928.81, RMSE = ₹32,060.40."),
        ("06", "Deployment via Streamlit", "Serialized with Joblib as house_rent_model.pkl and served here for real-time inference without retraining."),
    ]
    steps_html = "".join(
        f'<div class="workflow-step">'
        f'<div class="step-badge">Step {num}</div>'
        f'<div class="step-title">{html.escape(title)}</div>'
        f'<div class="step-desc">{html.escape(desc)}</div>'
        f'</div>'
        for num, title, desc in steps
    )
    st.markdown(f'<div class="workflow-grid">{steps_html}</div>', unsafe_allow_html=True)

    st.markdown(
        """
<div class="disclaimer-box">
    <strong>Important Disclaimer:</strong> Predictions generated by this application are statistical
    estimates based on historical listing data (posted May–July 2022) and are <strong>not guaranteed
    market rental prices</strong>. Factors not used by this trained model—such as exact micro-locality,
    building age, amenities, parking, society maintenance, negotiation, and current market demand—can
    significantly impact actual rent.
</div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="app-footer">House Rent Prediction System · Pre-trained Linear Regression · Built with Streamlit</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="House Rent Prediction System",
        page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else "🏠",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    inject_custom_css()
    render_header()

    # Load pre-trained model once (cached across reruns)
    try:
        model, _expected_features, version_note = get_cached_model()
    except Exception as exc:
        st.error(
            "Unable to load the trained model (`house_rent_model.pkl`). "
            f"Details: {exc}"
        )
        st.stop()

    reference_df = load_reference_dataset(DATASET_PATH)

    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None

    submitted, values = render_property_form()

    if submitted:
        errors, advisories = validate_inputs(**values)
        if errors:
            st.session_state["last_prediction"] = None
            for err in errors:
                st.error(err)
        else:
            try:
                input_df = build_input_dataframe(**values)
                displayed_rent, raw_rent = predict_rent(model, input_df)
                st.session_state["last_prediction"] = {
                    "displayed_rent": displayed_rent,
                    "raw_rent": raw_rent,
                    "inputs": values,
                    "advisories": advisories,
                }
            except Exception as exc:
                st.session_state["last_prediction"] = None
                st.error(
                    f"Prediction failed while evaluating the submitted property. Details: {exc}"
                )

    render_prediction_result(st.session_state["last_prediction"], reference_df)
    render_model_information(version_note, reference_df)
    render_about_section()


if __name__ == "__main__":
    main()
