import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# -------------------------------------------------
# 1. File paths
# -------------------------------------------------

FOLDER = Path(__file__).resolve().parent
DATA_FILE = FOLDER / "bank.csv"
MODEL_FILE = FOLDER / "logistic_model.joblib"


# -------------------------------------------------
# 2. Train and save the Logistic Regression model
# -------------------------------------------------

def train_model():
    # Read the Bank Marketing dataset.
    # The columns in bank.csv are separated by semicolons.
    df = pd.read_csv(DATA_FILE, sep=";")

    columns = ["age", "balance", "y"]

    print("Dataset rows:", len(df))

    # LLM-suggested checks: missing values and zero balances.
    print("Missing values:\n", df[columns].isna().sum())
    print("Zero balances:", (df["balance"] == 0).sum())

    # Independently verify the suggested checks.
    print(
        "Missing balance (check):",
        len(df) - df["balance"].count()
    )
    print(
        "Zero balances (check):",
        len(df[df["balance"] == 0])
    )

    # Keep zero balances because they can be genuine values.
    # Remove only rows missing a required value.
    df = df.dropna(subset=columns)
    print("Rows after cleaning:", len(df))

    # Convert the target labels into numeric values:
    # no = 0 and yes = 1.
    X = df[["age", "balance"]]
    y = df["y"].map({"no": 0, "yes": 1})

    # Split the dataset into 80% training and 20% testing data.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Create a pipeline containing scaling and Logistic Regression.
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    # Train the pipeline.
    model.fit(X_train, y_train)

    print("Training:", len(X_train), "Testing:", len(X_test))
    print("Test accuracy:", round(model.score(X_test, y_test), 3))

    # Save the complete fitted pipeline.
    joblib.dump(model, MODEL_FILE)
    print("Model saved:", MODEL_FILE.name)


# -------------------------------------------------
# 3. Build the Streamlit application
# -------------------------------------------------



def show_app():
    import streamlit as st

    # Page configuration
    st.set_page_config(
        page_title="Bank Subscription Predictor",
        page_icon="🏦",
        layout="wide"
    )

    # Custom CSS
    st.markdown("""
        <style>
        .stApp {
            background-color: #f3f6fb;
        }

        .main-title {
            font-size: 36px;
            font-weight: 800;
            color: #ffffff;
            text-align: center;
        }

        .subtitle {
            font-size: 16px;
            color: #dce6f5;
            text-align: center;
        }

        .header-box {
            background: linear-gradient(120deg, #102a43, #176b87);
            padding: 35px;
            border-radius: 18px;
            margin-bottom: 25px;
        }

        .section-title {
            color: #102a43;
            font-size: 23px;
            font-weight: 700;
        }

        div.stButton > button {
            background: linear-gradient(90deg, #176b87, #2196a6);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 12px;
            font-size: 17px;
            font-weight: bold;
            width: 100%;
        }

        div.stButton > button:hover {
            background: #102a43;
            color: white;
        }
        </style>
    """, unsafe_allow_html=True)

    # Check model and dataset
    if not MODEL_FILE.exists():
        if not DATA_FILE.exists():
            st.error(
                "Please place bank.csv in the same folder "
                "as this Python file."
            )
            st.stop()

        with st.spinner("Training the prediction model..."):
            train_model()

    # Load trained model
    model = joblib.load(MODEL_FILE)

    # Header
    st.markdown("""
        <div class="header-box">
            <div class="main-title">
                🏦 Bank Subscription Predictor
            </div>
            <div class="subtitle">
                Machine Learning Application | Logistic Regression
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.write(
        "Predict whether a customer is likely to subscribe "
        "to a bank term deposit."
    )

    # Two-column layout
    left, right = st.columns([1, 1], gap="large")

    # Left column: Customer information
    with left:
        st.markdown(
            '<p class="section-title">👤 Customer Information</p>',
            unsafe_allow_html=True
        )

        with st.container(border=True):
            age = st.number_input(
                "Customer Age",
                min_value=18,
                max_value=100,
                value=35,
                step=1
            )

            balance = st.number_input(
                "Account Balance (€)",
                value=1000,
                step=100
            )

            predict_button = st.button(
                "🔍 Predict Subscription",
                use_container_width=True
            )

    # Right column: Prediction result
    with right:
        st.markdown(
            '<p class="section-title">📊 Prediction Result</p>',
            unsafe_allow_html=True
        )

        with st.container(border=True):

            if predict_button:

                # Prepare customer data
                customer = pd.DataFrame({
                    "age": [age],
                    "balance": [balance]
                })

                # Make prediction
                prediction = model.predict(customer)[0]

                probability = model.predict_proba(customer)[0][1]

                no_probability = 1 - probability

                # Convert predicted value into Yes or No
                predicted_class = (
                    "Yes" if prediction == 1 else "No"
                )

                # Display predicted class
                st.markdown("### 🎯 Predicted Class")

                if prediction == 1:
                    st.success(
                        "✅ Predicted Class: YES\n\n"
                        "Customer is predicted to SUBSCRIBE."
                    )
                else:
                    st.warning(
                        "❌ Predicted Class: NO\n\n"
                        "Customer is predicted NOT TO SUBSCRIBE."
                    )

                # Display probabilities
                st.markdown("### 📊 Subscription Probability")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        label="Yes Probability",
                        value=f"{probability:.2%}"
                    )

                with col2:
                    st.metric(
                        label="No Probability",
                        value=f"{no_probability:.2%}"
                    )

                # Progress bar
                st.write("Probability of Subscription (Yes)")
                st.progress(float(probability))

                # Explanation
                st.caption(
                    "The predicted class and probabilities are "
                    "model estimates based only on customer age "
                    "and account balance."
                )

            else:
                st.info(
                    "Enter customer information and click "
                    "'Predict Subscription' to see the result."
                )

    # Footer
    st.markdown("---")

    st.markdown(
        "<center style='color:gray;'>"
        "Developed using Python, Streamlit and Scikit-learn"
        "</center>",
        unsafe_allow_html=True
    )




# -------------------------------------------------
# 4. Main program
# -------------------------------------------------

if __name__ == "__main__":
    if "--train" in sys.argv:
        if not DATA_FILE.exists():
            sys.exit("Place bank.csv beside your Python file before training.")

        train_model()
    else:
        show_app()
