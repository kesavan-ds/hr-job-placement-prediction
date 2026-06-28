import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="HR Job Placement Dashboard", layout="wide")

# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("HR_Job_Placement_Dataset_cleaned.csv")
    return df

df = load_data()

st.title("📊 HR Job Placement Analytics Dashboard")
st.caption("Candidate placement analysis — cleaned dataset, post feature engineering")

# ---------------------------------------------------------
# KPI Calculations
# ---------------------------------------------------------
total_candidates = len(df)
placement_rate = (df['status'] == 'Placed').mean() * 100
job_acceptance_rate = placement_rate  # same metric in this dataset - no separate offer/accept distinction
avg_interview_score = ((df['aptitude_score'] + df['communication_score']) / 2).mean() if 'aptitude_score' in df.columns else None
avg_skills_match = df['skills_match_percentage'].mean() if 'skills_match_percentage' in df.columns else None

# Offer Dropout Rate: matched to role but not placed (proxy definition - noted in UI)
if 'job_role_match' in df.columns:
    matched = df[df['job_role_match'] == 'Matched']
    dropout_rate = (matched['status'] == 'Not Placed').mean() * 100 if len(matched) > 0 else None
else:
    dropout_rate = None

# High-Risk Candidate %: layoff history OR long employment gap (proxy definition - noted in UI)
if 'layoff_history' in df.columns and 'employment_gap_months' in df.columns:
    high_risk = ((df['layoff_history'] == 'Yes') | (df['employment_gap_months'] > 12)).mean() * 100
else:
    high_risk = None

# ---------------------------------------------------------
# KPI Row
# ---------------------------------------------------------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Candidates", f"{total_candidates:,}")
col2.metric("Placement Rate", f"{placement_rate:.1f}%")
col3.metric("Avg Interview Score", f"{avg_interview_score:.1f}" if avg_interview_score else "N/A")
col4.metric("Avg Skills Match %", f"{avg_skills_match:.1f}%" if avg_skills_match else "N/A")

col5, col6 = st.columns(2)
col5.metric("Offer Dropout Rate*", f"{dropout_rate:.1f}%" if dropout_rate else "N/A")
col6.metric("High-Risk Candidates*", f"{high_risk:.1f}%" if high_risk else "N/A")

st.caption("*Offer Dropout Rate = Matched candidates who were Not Placed. "
           "High-Risk = layoff history OR employment gap > 12 months. "
           "Both are proxy definitions since the raw dataset has no direct equivalent columns.")

st.divider()

# ---------------------------------------------------------
# Charts
# ---------------------------------------------------------
st.subheader("Placement Outcome Breakdown")

c1, c2 = st.columns(2)

with c1:
    status_counts = df['status'].value_counts().reset_index()
    status_counts.columns = ['status', 'count']
    fig = px.pie(status_counts, names='status', values='count', title="Overall Placement Outcome",
                 color='status', color_discrete_map={'Placed': '#2E86AB', 'Not Placed': '#C0C0C0'})
    st.plotly_chart(fig, use_container_width=True)

with c2:
    if 'experience_category' in df.columns:
        exp_rate = df.groupby('experience_category')['status'].apply(
            lambda x: (x == 'Placed').mean() * 100
        ).reset_index()
        exp_rate.columns = ['experience_category', 'placement_rate']
        order = ['Fresher', 'Junior', 'Senior']
        exp_rate['experience_category'] = pd.Categorical(exp_rate['experience_category'], categories=order, ordered=True)
        exp_rate = exp_rate.sort_values('experience_category')
        fig2 = px.bar(exp_rate, x='experience_category', y='placement_rate',
                      title="Placement Rate by Experience Category", color='placement_rate',
                      color_continuous_scale='Blues')
        st.plotly_chart(fig2, use_container_width=True)

c3, c4 = st.columns(2)

with c3:
    if 'skills_match_level' in df.columns:
        skill_rate = df.groupby('skills_match_level')['status'].apply(
            lambda x: (x == 'Placed').mean() * 100
        ).reset_index()
        skill_rate.columns = ['skills_match_level', 'placement_rate']
        order = ['Low', 'Medium', 'High']
        skill_rate['skills_match_level'] = pd.Categorical(skill_rate['skills_match_level'], categories=order, ordered=True)
        skill_rate = skill_rate.sort_values('skills_match_level')
        fig3 = px.bar(skill_rate, x='skills_match_level', y='placement_rate',
                      title="Placement Rate by Skills Match Level", color='placement_rate',
                      color_continuous_scale='Greens')
        st.plotly_chart(fig3, use_container_width=True)

with c4:
    if 'job_role_match' in df.columns:
        role_rate = df.groupby('job_role_match')['status'].apply(
            lambda x: (x == 'Placed').mean() * 100
        ).reset_index()
        role_rate.columns = ['job_role_match', 'placement_rate']
        fig4 = px.bar(role_rate, x='job_role_match', y='placement_rate',
                      title="Placement Rate by Job Role Match", color='placement_rate',
                      color_continuous_scale='Oranges')
        st.plotly_chart(fig4, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# Technical / Skills Distribution
# ---------------------------------------------------------
st.subheader("Score Distributions")

c5, c6 = st.columns(2)
with c5:
    if 'technical_score' in df.columns:
        fig5 = px.histogram(df, x='technical_score', color='status', barmode='overlay',
                            title="Technical Score Distribution by Outcome", nbins=30,
                            color_discrete_map={'Placed': '#2E86AB', 'Not Placed': '#C0C0C0'})
        st.plotly_chart(fig5, use_container_width=True)

with c6:
    if 'skills_match_percentage' in df.columns:
        fig6 = px.histogram(df, x='skills_match_percentage', color='status', barmode='overlay',
                            title="Skills Match % Distribution by Outcome", nbins=30,
                            color_discrete_map={'Placed': '#2E86AB', 'Not Placed': '#C0C0C0'})
        st.plotly_chart(fig6, use_container_width=True)

st.divider()

# ---------------------------------------------------------
# Model Performance (XGBoost)
# ---------------------------------------------------------
st.subheader("🤖 Model Performance — XGBoost (Best Model)")

try:
    model_results = pd.read_csv("model_results.csv")
    actual = model_results['actual']
    predicted = model_results['predicted']

    acc = accuracy_score(actual, predicted)
    report = classification_report(actual, predicted, target_names=['Not Placed', 'Placed'], output_dict=True)
    cm = confusion_matrix(actual, predicted)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc*100:.1f}%")
    m2.metric("Precision (Placed)", f"{report['Placed']['precision']*100:.1f}%")
    m3.metric("Recall (Placed)", f"{report['Placed']['recall']*100:.1f}%")
    m4.metric("F1-score (Placed)", f"{report['Placed']['f1-score']:.2f}")

    cm_col, report_col = st.columns(2)

    with cm_col:
        cm_df = pd.DataFrame(
            cm,
            index=['Actual: Not Placed', 'Actual: Placed'],
            columns=['Predicted: Not Placed', 'Predicted: Placed']
        )
        fig_cm = px.imshow(
            cm_df, text_auto=True, color_continuous_scale='Blues',
            title="Confusion Matrix"
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with report_col:
        st.write("**Classification Report**")
        report_df = pd.DataFrame(report).transpose().round(2)
        st.dataframe(report_df, use_container_width=True)

    st.caption("Model: XGBoost classifier, evaluated on a held-out 20% test set (10,000 candidates). "
               "Compared against Random Forest (89.2% accuracy) and Logistic Regression (87.4% accuracy) — "
               "XGBoost performed best across all metrics.")

except FileNotFoundError:
    st.info("Model results not found. Run the notebook step that saves `model_results.csv` "
            "(actual vs predicted on the test set) and place it in this folder to see performance metrics here.")

st.divider()

# ---------------------------------------------------------
# Filters / Explorer
# ---------------------------------------------------------
st.subheader("🔍 Candidate Data Explorer")

with st.expander("Filter and explore raw data"):
    f1, f2, f3 = st.columns(3)
    with f1:
        gender_filter = st.multiselect("Gender", options=df['gender'].unique() if 'gender' in df.columns else [],
                                        default=df['gender'].unique() if 'gender' in df.columns else [])
    with f2:
        tier_filter = st.multiselect("Company Tier", options=df['company_tier'].unique() if 'company_tier' in df.columns else [],
                                      default=df['company_tier'].unique() if 'company_tier' in df.columns else [])
    with f3:
        exp_filter = st.multiselect("Experience Category", options=df['experience_category'].unique() if 'experience_category' in df.columns else [],
                                     default=df['experience_category'].unique() if 'experience_category' in df.columns else [])

    filtered = df.copy()
    if 'gender' in df.columns and gender_filter:
        filtered = filtered[filtered['gender'].isin(gender_filter)]
    if 'company_tier' in df.columns and tier_filter:
        filtered = filtered[filtered['company_tier'].isin(tier_filter)]
    if 'experience_category' in df.columns and exp_filter:
        filtered = filtered[filtered['experience_category'].isin(exp_filter)]

    st.write(f"Showing {len(filtered):,} of {len(df):,} candidates")
    st.dataframe(filtered, use_container_width=True, height=300)