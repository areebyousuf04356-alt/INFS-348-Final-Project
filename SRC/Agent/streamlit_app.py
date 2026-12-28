import sys
from pathlib import Path

import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)


def find_project_root(start: Path) -> Path:
    """Find the repository root by locating the expected transaction dataset."""
    for candidate in (start, *start.parents):
        for folder_name in ("Data", "data"):
            if (candidate / folder_name / "credit_card_fraud_2026.csv").exists():
                return candidate
    # The app is expected to live in the repository root if the dataset
    # cannot be found. A clear error is shown below in that case.
    return start


PROJECT_ROOT = find_project_root(Path(__file__).resolve().parent)

# Add common project locations so the existing agent module can be imported
# whether it is stored at the repository root or under src/.
IMPORT_PATHS = [
    PROJECT_ROOT,
    PROJECT_ROOT / "src",
    PROJECT_ROOT / "src" / "ai_agent",
    PROJECT_ROOT / "agent",
    PROJECT_ROOT / "AI-Agent",
    PROJECT_ROOT / "AI_Agent",
]
for import_path in IMPORT_PATHS:
    if import_path.exists():
        sys.path.insert(0, str(import_path))


def find_dataset() -> Path | None:
    for folder_name in ("Data", "data"):
        candidate = PROJECT_ROOT / folder_name / "credit_card_fraud_2026.csv"
        if candidate.exists():
            return candidate
    return None


@st.cache_data
def load_transactions(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


st.title("💳 Credit Card Fraud Detection")
st.subheader("AI-Powered Transaction Analysis")
st.write(
    "Select a transaction from the project dataset to evaluate its fraud risk "
    "and review the factors contributing to the prediction."
)

DATA_PATH = find_dataset()

if DATA_PATH is None:
    st.error(
        "The transaction dataset could not be found. Expected "
        "`Data/credit_card_fraud_2026.csv` (or "
        "`data/credit_card_fraud_2026.csv`) in the repository."
    )
    st.info(
        "Check that the CSV is committed to GitHub and that the folder name "
        "and filename match the expected path."
    )
    st.stop()

try:
    df = load_transactions(str(DATA_PATH))
except Exception as error:
    st.error(f"Unable to load the transaction dataset: {error}")
    st.stop()

required_columns = {"transaction_id", "is_fraud"}
missing_columns = required_columns.difference(df.columns)
if missing_columns:
    st.error(
        "The dataset is missing required column(s): "
        + ", ".join(sorted(missing_columns))
    )
    st.stop()

if df.empty:
    st.warning("The transaction dataset contains no records.")
    st.stop()

try:
    from agent import analyze_transaction
except Exception as error:
    st.error(
        "The existing AI agent could not be imported. The app expects "
        "`analyze_transaction` to be available from the `agent` module."
    )
    st.code(str(error))
    st.info(
        "Check the location of the agent module and make sure all of its "
        "dependencies are listed in requirements.txt."
    )
    st.stop()


transaction_ids = df["transaction_id"].astype(str).tolist()

st.divider()
st.subheader("Select a transaction")

selected_transaction_id = st.selectbox(
    "Transaction ID",
    options=transaction_ids,
    index=0,
)

if st.button("Analyze transaction", type="primary", use_container_width=False):
    try:
        row = df[
            df["transaction_id"].astype(str) == str(selected_transaction_id)
        ].iloc[0]

        # Exclude the transaction identifier and actual target label so they
        # are not passed to the prediction agent.
        transaction = row.drop(
            labels=["transaction_id", "is_fraud"]
        ).to_dict()

        with st.spinner("Analyzing transaction..."):
            result = analyze_transaction(transaction)

        st.divider()
        st.subheader("Analysis results")

        prediction = result.get("prediction", "Not available")
        fraud_probability = result.get("fraud_probability")
        threshold = result.get("classification_threshold")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Fraud classification", str(prediction))

        with col2:
            if fraud_probability is not None:
                st.metric("Fraud probability", f"{float(fraud_probability):.2%}")
            else:
                st.metric("Fraud probability", "Not available")

        with col3:
            if threshold is not None:
                st.metric("Classification threshold", f"{float(threshold):.2%}")
            else:
                st.metric("Classification threshold", "Not available")

        st.subheader("Top contributing features")
        features = result.get("top_contributing_features", "Not available")

        if isinstance(features, pd.DataFrame):
            st.dataframe(features, use_container_width=True)
        elif isinstance(features, (list, dict)):
            try:
                feature_table = pd.DataFrame(features)
                if not feature_table.empty:
                    st.dataframe(feature_table, use_container_width=True)
                else:
                    st.write(features)
            except (ValueError, TypeError):
                st.write(features)
        else:
            st.write(features)

        st.subheader("AI-generated explanation")
        st.write(result.get("explanation", "No explanation was returned."))

    except Exception as error:
        st.error(f"Transaction analysis failed: {error}")

st.divider()
st.caption("Credit Card Fraud Detection — powered by the project's existing AI agent.")
