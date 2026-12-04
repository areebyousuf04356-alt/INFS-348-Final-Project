import sys
from pathlib import Path

import gradio as gr
import pandas as pd

# Locate the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Locate the transaction dataset
DATA_PATH = (
    PROJECT_ROOT
    / "Data"
    / "credit_card_fraud_2026.csv"
)

# Import the existing AI agent
from agent import analyze_transaction

# Load transaction data
df = pd.read_csv(DATA_PATH)

# Create transaction ID choices
transaction_ids = df["transaction_id"].astype(str).tolist()


def analyze_selected_transaction(transaction_id):
    """Analyze the selected transaction using the existing AI agent."""

    try:
        # Retrieve the selected transaction
        row = df[
            df["transaction_id"].astype(str) == str(transaction_id)
        ].iloc[0]

        # Remove ID and target columns before prediction
        transaction = row.drop(
            labels=["transaction_id", "is_fraud"]
        ).to_dict()

        # Run the existing AI agent
        result = analyze_transaction(transaction)

        # Format SHAP feature contributions
        features = result["top_contributing_features"]

        if isinstance(features, (list, dict)):
            features = pd.DataFrame(features).to_markdown(index=False)

        return (
            result["prediction"],
            f'{result["fraud_probability"]:.2%}',
            f'{result["classification_threshold"]:.2%}',
            str(features),
            result["explanation"]
        )

    except Exception as error:
        return (
            "Error",
            "N/A",
            "N/A",
            "N/A",
            str(error)
        )


# Build the Gradio interface
with gr.Blocks(title="Credit Card Fraud Detection") as demo:

    gr.Markdown(
        """
        # Credit Card Fraud Detection
        ### AI-Powered Transaction Analysis

        Select a transaction from the dataset to analyze its
        fraud risk and view the contributing factors.
        """
    )

    transaction_input = gr.Dropdown(
        choices=transaction_ids,
        label="Select Transaction ID",
        value=transaction_ids[0] if transaction_ids else None
    )

    analyze_button = gr.Button(
        "Analyze Transaction",
        variant="primary"
    )

    gr.Markdown("## Analysis Results")

    prediction_output = gr.Textbox(
        label="Fraud Classification"
    )

    probability_output = gr.Textbox(
        label="Fraud Probability"
    )

    threshold_output = gr.Textbox(
        label="Classification Threshold"
    )

    features_output = gr.Markdown(
        label="Top Contributing Features"
    )

    explanation_output = gr.Markdown(
        label="AI-Generated Explanation"
    )

    analyze_button.click(
        fn=analyze_selected_transaction,
        inputs=transaction_input,
        outputs=[
            prediction_output,
            probability_output,
            threshold_output,
            features_output,
            explanation_output
        ]
    )


# Launch the application
if __name__ == "__main__":
    demo.launch()
