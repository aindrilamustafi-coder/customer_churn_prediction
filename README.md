# Customer Churn Prediction | ChurnIQ

An end-to-end Machine Learning project that predicts customer churn using customer demographics, service subscriptions, tenure, and billing information.

The project includes a trained Logistic Regression model, an interactive Streamlit dashboard, customer churn analytics, model evaluation visualizations, and business-oriented retention recommendations.

**Live Application:** https://customerchurnprediction-anqqve6v4hsgotymluvvq8.streamlit.app/

---

## Project Overview

Customer churn refers to the situation where customers stop using a company's products or services.

Retaining existing customers is important for businesses because losing customers can affect revenue and long-term growth.

This project uses Machine Learning to identify customers who are likely to leave a service provider. It also provides insights into customer behaviour to help businesses understand potential churn patterns.

## Key Features

- **Customer Churn Prediction:** Predicts whether a customer is likely to churn based on their details.
- **Churn Probability:** Displays the estimated probability of customer churn.
- **Customer Analytics Dashboard:** Visualizes churn distribution, churn by contract, monthly charges, and customer tenure.
- **Model Evaluation:** Displays Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrix, classification report, and ROC curve.
- **Feature Importance:** Identifies features with the strongest Logistic Regression coefficients.
- **Retention Recommendations:** Suggests possible customer retention strategies based on customer characteristics.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Streamlit |
| Machine Learning | Scikit-learn |
| Model | Logistic Regression |
| Model Serialization | Joblib |
| Deployment | Streamlit Community Cloud |
| Dataset | IBM Telco Customer Churn Dataset |

## Machine Learning Workflow

1. **Data Collection:** Loaded the Telco Customer Churn dataset.
2. **Data Cleaning:** Removed duplicates, handled missing values, and converted data types.
3. **Exploratory Data Analysis:** Examined churn patterns across customer contracts, internet services, and tenure.
4. **Feature Engineering:** Created additional features such as number of subscribed services, average charge, and charge gap.
5. **Data Preprocessing:** Applied median imputation, standard scaling, categorical imputation, and one-hot encoding.
6. **Model Training:** Trained a Logistic Regression model using a training dataset.
7. **Model Evaluation:** Evaluated model performance using a separate test dataset.
8. **Deployment:** Developed and deployed an interactive Streamlit application.

## Model Evaluation

The model is evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall prediction correctness |
| Precision | Measures how many predicted churn cases were actually churn cases |
| Recall | Measures how many actual churn cases were identified |
| F1-score | Balances precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between churn classes |

**Actual Model Results:**

Fill in these values using the Model Evaluation page of the deployed application.

| Metric | Result |
|---|---|
| Accuracy | [Add actual result] |
| Precision | [Add actual result] |
| Recall | [Add actual result] |
| F1-score | [Add actual result] |
| ROC-AUC | [Add actual result] |

## Project Structure

```text
customer_churn_prediction/
│
├── app.py
├── customer_churn.py
├── features.py
├── churn_model.pkl
├── model_evaluation.pkl
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/aindrilamustafi-coder/customer_churn_prediction.git
```

**2. Navigate to the project directory**

```bash
cd customer_churn_prediction
```

**3. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your browser.

**Note:** The training script downloads the dataset using KaggleHub. To retrain the model, configure the required Kaggle access. The deployed application uses the saved model and evaluation files.

## Dataset

The project uses the Telco Customer Churn dataset, which contains information about customer demographics, services, contracts, billing, tenure, and churn status.

Dataset source:"https://huggingface.co/spaces/Wenny/Telco-Customer-Churn/resolve/main/WA_Fn-UseC_-Telco-Customer-Churn.csv"

## Future Improvements

- Experiment with Random Forest, XGBoost, and other classification algorithms.
- Improve model performance through hyperparameter tuning.
- Add customer segmentation to identify different customer groups.
- Introduce more advanced explainability techniques.
- Develop a more comprehensive retention strategy dashboard.

## Live Demo

Try the deployed application:

https://customerchurnprediction-anqqve6v4hsgotymluvvq8.streamlit.app/

---

**Project:** Customer Churn Prediction – ChurnIQ  
**Domain:** Machine Learning | Predictive Analytics | Customer Analytics
