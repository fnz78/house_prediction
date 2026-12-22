# House Rent Prediction System

An end-to-end **Streamlit** web application that predicts monthly residential rent across six major Indian cities using a pre-trained **Linear Regression** model exported from Kaggle (`house_rent_model.pkl`).

> **Target Variable:** Monthly house **Rent** (in Indian Rupees, `₹`), **not** property sale price.

---

## Project Structure

```text
House-Rent-Prediction/
├── app.py                   # Main Streamlit web application (inference only)
├── house_rent_model.pkl     # Pre-trained Kaggle Linear Regression pipeline
├── House_Rent_Dataset.csv   # Optional dataset for historical market context charts
├── notebooke5cae7093c.ipynb # Original Kaggle training notebook (reference)
├── requirements.txt         # Python dependencies
├── README.md                # Project documentation
├── assets/
│   └── logo.png             # Application brand logo
├── .streamlit/
│   └── config.toml          # Light theme configuration
└── .gitignore               # Git ignore rules
```

---

## Features

- **Real-time rent prediction** using the exact pre-trained `house_rent_model.pkl` pipeline (no retraining inside Streamlit).
- **Exact model schema alignment:** constructs a single-row Pandas DataFrame with the exact 9 features and order expected by the model.
- **Comprehensive input validation:** rejects non-positive sizes/BHK/bathrooms, negative floor numbers below `-2`, `Floor_Number > Total_Floors`, and unsupported categorical options.
- **Indian Rupee (INR) formatting** with lakhs/crores grouping (e.g., `₹1,25,000.00`) and non-negative clamping.
- **Optional Plotly visualizations:** compares your estimated rent against actual median & IQR rents from `House_Rent_Dataset.csv` (automatically skipped if the CSV is not present).
- **Transparent model metadata:** displays the exact verified evaluation metrics from the Kaggle training notebook.
- **Clean, responsive UI:** light theme, dark navy typography, subtle blue accents, and clear disclaimer messaging.

---

## Model Overview

| Attribute | Details |
| :--- | :--- |
| **Algorithm** | Linear Regression (`TransformedTargetRegressor` with `np.log1p` / `np.expm1`) |
| **Preprocessing** | `ColumnTransformer` with `SimpleImputer` (median / most frequent) and `OneHotEncoder(handle_unknown="ignore")` |
| **Training Platform** | Kaggle (`scikit-learn 1.6.1`) |
| **Dataset** | `House_Rent_Dataset.csv` (4,746 records) |
| **Train / Test Split** | 3,796 train / 950 test (80% / 20%, `random_state=42`) |
| **Model Artifact** | `house_rent_model.pkl` |

### Verified Hold-out Test Metrics

Recorded directly from the executed Kaggle notebook (Cell 13) and cross-verified against `house_rent_model.pkl` on the exact same test split (`n = 950`):

- **R² Score:** `0.7421`
- **Mean Absolute Error (MAE):** `₹11,928.81`
- **Root Mean Squared Error (RMSE):** `₹32,060.40`

### Exact Input Features (in order)

1. `BHK` — Number of bedrooms, hall, and kitchen
2. `Size` — Property area in square feet
3. `Bathroom` — Number of bathrooms
4. `Floor_Number` — Floor level (`-2` = Lower Basement, `-1` = Upper Basement, `0` = Ground Floor, `1+` = Floor number)
5. `Total_Floors` — Total floors in the building
6. `City` — `Mumbai`, `Chennai`, `Bangalore`, `Hyderabad`, `Delhi`, `Kolkata`
7. `Area Type` — `Super Area`, `Carpet Area`, `Built Area` *(note: only 2 records in the dataset)*
8. `Furnishing Status` — `Furnished`, `Semi-Furnished`, `Unfurnished`
9. `Tenant Preferred` — `Bachelors`, `Family`, `Bachelors/Family`

---

## Running Locally

### 1. Create and activate a virtual environment (recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit app

```bash
streamlit run app.py
```

The app opens automatically in your browser at `http://localhost:8501`.

> **Compatibility Note:** `house_rent_model.pkl` was serialized in Kaggle using `scikit-learn 1.6.1`. On Python 3.11–3.13, `requirements.txt` installs `scikit-learn==1.6.1` directly. On Python 3.14+, `app.py` applies a small **read-only in-memory compatibility shim** while loading the model—without modifying `house_rent_model.pkl` or changing predictions.

---

## Deploying on Streamlit Community Cloud

1. Push this project folder to a GitHub repository (make sure `app.py`, `house_rent_model.pkl`, `requirements.txt`, `assets/logo.png`, and `.streamlit/config.toml` are committed; `House_Rent_Dataset.csv` is optional for market comparison charts).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select your repository and branch, and set **Main file path** to `app.py`.
4. Under **Advanced settings**, choose Python **3.11** or **3.12** so `scikit-learn==1.6.1` matches the Kaggle training environment natively.
5. Click **Deploy**.

---

## Disclaimer

Predictions produced by this application are **statistical estimates** derived from historical rental listings (May–July 2022) and are **not guaranteed current market rents**. Real-world rental prices depend on factors outside the trained model's features, including micro-locality, building age, amenities, parking, society maintenance fees, negotiation, and live market demand.
