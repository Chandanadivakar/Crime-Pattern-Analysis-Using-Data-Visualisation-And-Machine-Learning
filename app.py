import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

st.title("Crime Data Visualization & Prediction Dashboard")

file = st.file_uploader("Upload Crime Dataset", type="csv")

if file:
    data = pd.read_csv(file)

    st.subheader("Dataset Preview")
    st.write(data.head())

    # -------------------------------
    # Preprocessing
    # -------------------------------
    data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
    data = data.dropna()

    data['Day'] = data['Date'].dt.date
    crime_per_day = data.groupby('Day').size()

    # -------------------------------
    # VISUALIZATIONS
    # -------------------------------
    st.subheader("Histogram: Crime Frequency")
    fig1, ax1 = plt.subplots()
    ax1.hist(crime_per_day)
    st.pyplot(fig1)

    st.subheader("Crime Type Distribution")
    fig2, ax2 = plt.subplots()
    data['Crime_Type'].value_counts().plot(kind='bar', ax=ax2)
    st.pyplot(fig2)

    st.subheader("Crime Severity Distribution")
    fig3, ax3 = plt.subplots()
    data['Severity'].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax3)
    st.pyplot(fig3)

    st.subheader("Crime Trend Over Time")
    fig4, ax4 = plt.subplots()
    crime_per_day.plot(ax=ax4)
    st.pyplot(fig4)

    st.subheader("Heatmap (Location vs Crime)")
    fig5, ax5 = plt.subplots()
    pivot = pd.crosstab(data['Location'], data['Crime_Type'])
    sns.heatmap(pivot, annot=True, ax=ax5)
    st.pyplot(fig5)

    # -------------------------------
    # MACHINE LEARNING MODEL
    # -------------------------------
    st.subheader("🔮 Crime Severity Prediction")

    le = LabelEncoder()

    data['Crime_Type_enc'] = le.fit_transform(data['Crime_Type'])
    data['Location_enc'] = le.fit_transform(data['Location'])
    data['Time_enc'] = le.fit_transform(data['Time'])
    data['Severity_enc'] = le.fit_transform(data['Severity'])

    X = data[['Crime_Type_enc', 'Location_enc', 'Time_enc']]
    y = data['Severity_enc']

    model = DecisionTreeClassifier()
    model.fit(X, y)

    # -------------------------------
    # USER INPUT (INTERACTIVE)
    # -------------------------------
    crime_type = st.selectbox("Select Crime Type", data['Crime_Type'].unique())
    location = st.selectbox("Select Location", data['Location'].unique())
    time = st.selectbox("Select Time", data['Time'].unique())

    # Encode input
    input_data = [[
        data['Crime_Type'].unique().tolist().index(crime_type),
        data['Location'].unique().tolist().index(location),
        data['Time'].unique().tolist().index(time)
    ]]

    # Predict
    if st.button("Predict Severity"):
        prediction = model.predict(input_data)

        severity_labels = list(data['Severity'].unique())
        st.success(f"Predicted Severity: {severity_labels[prediction[0]]}")

    # -------------------------------
    # Insights
    # -------------------------------
    st.subheader("Insights")
    st.write("Most Common Crime:", data['Crime_Type'].mode()[0])
    st.write("Most Dangerous Location:", data['Location'].mode()[0])
    st.write("Most Frequent Time:", data['Time'].mode()[0])