import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Set page configuration
st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="❤",
    layout="wide"
)

# Load models and preprocessor
@st.cache_resource
def load_models():
    """Load the trained models and preprocessor"""
    try:
        rf_model = joblib.load('Models/random_forest_model.pkl')
        dt_model = joblib.load('Models/decision_tree_model.pkl')
        preprocessor = joblib.load('Models/preprocessor.pkl')
        return rf_model, dt_model, preprocessor
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

# Load dataset for reference
@st.cache_data
def load_data():
    """Load the telecom churn dataset"""
    df = pd.read_csv('Dataset/churn.csv')
    return df

# Main app
def main():
    st.title("📱 Telecom Customer Churn Prediction")
    st.markdown("""
    This application predicts whether a telecom customer will churn (leave the service) 
    using **Random Forest** and **Decision Tree** machine learning models.
    """)
    
    # Load models and data
    rf_model, dt_model, preprocessor = load_models()
    df = load_data()
    
    if rf_model is None or dt_model is None or preprocessor is None:
        st.error("Failed to load models. Please ensure the model files exist in the Models/ directory.")
        return
    
    # Create sidebar for navigation
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox(
        "Choose a page",
        ["📊 Dataset Overview", "🤖 Model Prediction", "📈 Model Performance", "ℹ️ About"]
    )
    
    if app_mode == "📊 Dataset Overview":
        show_dataset_overview(df)
    elif app_mode == "🤖 Model Prediction":
        show_prediction_interface(df, rf_model, dt_model, preprocessor)
    elif app_mode == "📈 Model Performance":
        show_model_performance(df, rf_model, dt_model, preprocessor)
    elif app_mode == "ℹ️ About":
        show_about_page()

def show_dataset_overview(df):
    st.header("📊 Telecom Churn Dataset Overview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Information")
        st.write(f"**Total Rows:** {df.shape[0]}")
        st.write(f"**Total Columns:** {df.shape[1]}")
        st.write(f"**Churn Rate:** {df['Churn'].mean():.2%}")
        
        # Show data types
        st.subheader("Data Types")
        dtype_df = pd.DataFrame(df.dtypes, columns=['Data Type'])
        st.dataframe(dtype_df)
    
    with col2:
        st.subheader("Sample Data")
        st.dataframe(df.head(10))
    
    # Show churn distribution
    st.subheader("Churn Distribution")
    fig, ax = plt.subplots(figsize=(8, 5))
    churn_counts = df['Churn'].value_counts()
    colors = ['#4CAF50', '#F44336']
    ax.pie(churn_counts.values, labels=['Not Churned', 'Churned'], 
           autopct='%1.1f%%', colors=colors, startangle=90)
    ax.axis('equal')
    st.pyplot(fig)
    
    # Show numerical features statistics
    st.subheader("Numerical Features Statistics")
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if 'Churn' in numerical_cols:
        numerical_cols.remove('Churn')
    st.dataframe(df[numerical_cols].describe())

def show_prediction_interface(df, rf_model, dt_model, preprocessor):
    st.header("🤖 Make Predictions")
    
    st.markdown("""
    Enter customer details below to predict whether they will churn.
    The app will use both Random Forest and Decision Tree models to make predictions.
    """)
    
    # Create input form
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # State selection
            states = sorted(df['State'].unique())
            state = st.selectbox("State", states, index=states.index('CA') if 'CA' in states else 0)
            
            # Account length
            account_length = st.slider("Account Length (months)", 
                                      min_value=int(df['Account length'].min()), 
                                      max_value=int(df['Account length'].max()),
                                      value=int(df['Account length'].median()))
            
            # Area code
            area_codes = sorted(df['Area code'].unique())
            area_code = st.selectbox("Area Code", area_codes)
            
            # International plan
            international_plan = st.selectbox("International Plan", ["No", "Yes"])
            
        with col2:
            # Voice mail plan
            voice_mail_plan = st.selectbox("Voice Mail Plan", ["No", "Yes"])
            
            # Number of voicemail messages
            num_vmail_messages = st.slider("Number of Voicemail Messages", 
                                          min_value=int(df['Number vmail messages'].min()), 
                                          max_value=int(df['Number vmail messages'].max()),
                                          value=int(df['Number vmail messages'].median()))
            
            # Day minutes
            total_day_minutes = st.slider("Total Day Minutes", 
                                         min_value=float(df['Total day minutes'].min()), 
                                         max_value=float(df['Total day minutes'].max()),
                                         value=float(df['Total day minutes'].median()))
            
            # Day calls
            total_day_calls = st.slider("Total Day Calls", 
                                       min_value=int(df['Total day calls'].min()), 
                                       max_value=int(df['Total day calls'].max()),
                                       value=int(df['Total day calls'].median()))
            
        with col3:
            # Evening minutes
            total_eve_minutes = st.slider("Total Evening Minutes", 
                                         min_value=float(df['Total eve minutes'].min()), 
                                         max_value=float(df['Total eve minutes'].max()),
                                         value=float(df['Total eve minutes'].median()))
            
            # Evening calls
            total_eve_calls = st.slider("Total Evening Calls", 
                                       min_value=int(df['Total eve calls'].min()), 
                                       max_value=int(df['Total eve calls'].max()),
                                       value=int(df['Total eve calls'].median()))
            
            # Night minutes
            total_night_minutes = st.slider("Total Night Minutes",
                                           min_value=float(df['Total night minutes'].min()),
                                           max_value=float(df['Total night minutes'].max()),
                                           value=float(df['Total night minutes'].median()))
            
            # Night calls
            total_night_calls = st.slider("Total Night Calls",
                                         min_value=int(df['Total night calls'].min()),
                                         max_value=int(df['Total night calls'].max()),
                                         value=int(df['Total night calls'].median()))
            
            # Customer service calls
            customer_service_calls = st.slider("Customer Service Calls",
                                              min_value=int(df['Customer service calls'].min()),
                                              max_value=int(df['Customer service calls'].max()),
                                              value=int(df['Customer service calls'].median()))
        
        # Submit button
        submitted = st.form_submit_button("Predict Churn")
    
    if submitted:
        # Create input dataframe
        input_data = pd.DataFrame({
            'State': [state],
            'Account length': [account_length],
            'Area code': [area_code],
            'International plan': [international_plan],
            'Voice mail plan': [voice_mail_plan],
            'Number vmail messages': [num_vmail_messages],
            'Total day minutes': [total_day_minutes],
            'Total day calls': [total_day_calls],
            'Total day charge': [total_day_minutes * 0.17],  # Approximate calculation
            'Total eve minutes': [total_eve_minutes],
            'Total eve calls': [total_eve_calls],
            'Total eve charge': [total_eve_minutes * 0.085],  # Approximate calculation
            'Total night minutes': [total_night_minutes],
            'Total night calls': [total_night_calls],
            'Total night charge': [total_night_minutes * 0.045],  # Approximate calculation
            'Total intl minutes': [df['Total intl minutes'].median()],  # Using median for simplicity
            'Total intl calls': [df['Total intl calls'].median()],  # Using median for simplicity
            'Total intl charge': [df['Total intl charge'].median()],  # Using median for simplicity
            'Customer service calls': [customer_service_calls]
        })
        
        # Preprocess input data
        input_data['International plan'] = (input_data['International plan'] == 'Yes').astype(int)
        input_data['Voice mail plan'] = (input_data['Voice mail plan'] == 'Yes').astype(int)
        
        # Apply preprocessing
        try:
            X_input = preprocessor.transform(input_data)
            
            # Make predictions
            rf_pred = rf_model.predict(X_input)[0]
            dt_pred = dt_model.predict(X_input)[0]
            
            # Get prediction probabilities
            rf_prob = rf_model.predict_proba(X_input)[0]
            dt_prob = dt_model.predict_proba(X_input)[0]
            
            # Display results
            st.subheader("Prediction Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### Random Forest Model")
                if rf_pred == 1:
                    st.error(f"**Prediction: CHURN** (Probability: {rf_prob[1]:.2%})")
                    st.markdown("⚠️ This customer is likely to leave the service.")
                else:
                    st.success(f"**Prediction: NO CHURN** (Probability: {rf_prob[0]:.2%})")
                    st.markdown("✅ This customer is likely to stay with the service.")
                
                # Show probability breakdown
                st.progress(rf_prob[1])
                st.caption(f"Churn probability: {rf_prob[1]:.2%}")
            
            with col2:
                st.markdown("### Decision Tree Model")
                if dt_pred == 1:
                    st.error(f"**Prediction: CHURN** (Probability: {dt_prob[1]:.2%})")
                    st.markdown("⚠️ This customer is likely to leave the service.")
                else:
                    st.success(f"**Prediction: NO CHURN** (Probability: {dt_prob[0]:.2%})")
                    st.markdown("✅ This customer is likely to stay with the service.")
                
                # Show probability breakdown
                st.progress(dt_prob[1])
                st.caption(f"Churn probability: {dt_prob[1]:.2%}")
            
            # Show agreement
            st.subheader("Model Agreement")
            if rf_pred == dt_pred:
                st.success("✅ Both models agree on the prediction!")
            else:
                st.warning("⚠️ Models disagree. Consider reviewing customer details.")
                
                # Show final recommendation based on Random Forest (usually more accurate)
                st.info(f"**Recommendation:** Use Random Forest prediction as it generally has higher accuracy.")
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")

def show_model_performance(df, rf_model, dt_model, preprocessor):
    st.header("📈 Model Performance Analysis")
    
    # Prepare data for evaluation
    X = df.drop('Churn', axis=1)
    y = df['Churn'].astype(int)
    
    # Apply preprocessing
    X['International plan'] = (X['International plan'] == 'Yes').astype(int)
    X['Voice mail plan'] = (X['Voice mail plan'] == 'Yes').astype(int)
    
    X_encoded = preprocessor.transform(X)
    
    # Split data (using same split as training)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    # Make predictions
    rf_pred = rf_model.predict(X_test)
    dt_pred = dt_model.predict(X_test)
    
    # Calculate metrics
    rf_accuracy = accuracy_score(y_test, rf_pred)
    rf_precision = precision_score(y_test, rf_pred)
    rf_recall = recall_score(y_test, rf_pred)
    rf_f1 = f1_score(y_test, rf_pred)
    
    dt_accuracy = accuracy_score(y_test, dt_pred)
    dt_precision = precision_score(y_test, dt_pred)
    dt_recall = recall_score(y_test, dt_pred)
    dt_f1 = f1_score(y_test, dt_pred)
    
    # Display metrics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Random Forest Performance")
        metrics_df_rf = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Value': [rf_accuracy, rf_precision, rf_recall, rf_f1]
        })
        st.dataframe(metrics_df_rf.style.format({'Value': '{:.4f}'}))
        
        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm_rf = confusion_matrix(y_test, rf_pred)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Churn', 'Churn'], 
                    yticklabels=['No Churn', 'Churn'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
    
    with col2:
        st.subheader("Decision Tree Performance")
        metrics_df_dt = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Value': [dt_accuracy, dt_precision, dt_recall, dt_f1]
        })
        st.dataframe(metrics_df_dt.style.format({'Value': '{:.4f}'}))
        
        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm_dt = confusion_matrix(y_test, dt_pred)
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Oranges', 
                    xticklabels=['No Churn', 'Churn'], 
                    yticklabels=['No Churn', 'Churn'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        st.pyplot(fig)
    
    # Comparison chart
    st.subheader("Model Comparison")
    comparison_df = pd.DataFrame({
        'Model': ['Random Forest', 'Decision Tree'],
        'Accuracy': [rf_accuracy, dt_accuracy],
        'Precision': [rf_precision, dt_precision],
        'Recall': [rf_recall, dt_recall],
        'F1-Score': [rf_f1, dt_f1]
    })
    
    fig, ax = plt.subplots(figsize=(10, 6))
    comparison_df.set_index('Model').plot(kind='bar', ax=ax)
    ax.set_ylabel('Score')
    ax.set_title('Model Performance Comparison')
    ax.legend(loc='upper right')
    st.pyplot(fig)
    
    # Recommendation
    st.subheader("Recommendation")
    if rf_accuracy > dt_accuracy:
        st.success("✅ **Random Forest** performs better overall and is recommended for predictions.")
    else:
        st.info("ℹ️ **Decision Tree** shows competitive performance. Both models can be used depending on the use case.")

def show_about_page():
    st.header("ℹ️ About This Application")
    
    st.markdown("""
    ## Telecom Customer Churn Prediction App
    
    This application uses machine learning models to predict whether a telecom customer 
    will churn (cancel their service). The models were trained on historical customer data.
    
    ### Features:
    
    1. **Dataset Overview**: Explore the telecom churn dataset with statistics and visualizations
    2. **Model Prediction**: Input customer details to get churn predictions from both models
    3. **Model Performance**: Compare the performance of Random Forest and Decision Tree models
    
    ### Models Used:
    
    - **Random Forest Classifier**: Ensemble method that combines multiple decision trees
    - **Decision Tree Classifier**: Simple tree-based model for classification
    
    ### Technical Details:
    
    - **Dataset**: Telecom Customer Churn Dataset from Kaggle
    - **Preprocessing**: One-hot encoding for categorical variables, binary encoding for yes/no features
    - **Training**: Models trained with 80/20 train-test split
    - **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score
    
    ### How to Use:
    
    1. Navigate to **"Model Prediction"** in the sidebar
    2. Enter customer details using the sliders and dropdowns
    3. Click **"Predict Churn"** to see predictions from both models
    4. Review model performance in the **"Model Performance"** section
    
    ### Files Structure:
    
    ```
    ├── app.py                    # This Streamlit application
    ├── Dataset/
    │   └── churn.csv            # Telecom churn dataset
    ├── Models/
    │   ├── random_forest_model.pkl    # Trained Random Forest model
    │   ├── decision_tree_model.pkl    # Trained Decision Tree model
    │   └── preprocessor.pkl           # Data preprocessor
    └── main.ipynb               # Jupyter notebook with model training code
    ```
    
    ### Running the App:
    
    To run this app locally:
    
    ```bash
    # Create virtual environment
    python -m venv myenv
    
    # Activate virtual environment
    # Windows:
    myenv\\Scripts\\activate
    # Mac/Linux:
    source myenv/bin/activate
    
    # Install dependencies
    pip install streamlit pandas numpy scikit-learn matplotlib seaborn joblib
    
    # Run the app
    streamlit run app.py
    ```
    """)

if __name__ == "__main__":
    main()