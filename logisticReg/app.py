import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

# PAGE CONFIG

st.set_page_config(
    page_title="Purchase Prediction App",
    page_icon="🛒",
    layout="centered"
)

# CUSTOM CSS

st.markdown("""
<style>

.stApp{
    background-color:#eef4ff;
}

/* Main Title */

.main-title{
    text-align:center;
    font-size:48px;
    font-weight:bold;
    color:#1f3b73;
    margin-bottom:8px;
}

/* Subtitle */

.sub-title{
    text-align:center;
    font-size:18px;
    color:#5c6b8a;
    margin-bottom:35px;
}

/* Button */

div.stButton > button{
    background-color:#4a90e2;
    color:white;
    border:none;
    border-radius:12px;
    height:3.2em;
    width:100%;
    font-size:18px;
    font-weight:bold;
}

div.stButton > button:hover{
    background-color:#357ABD;
    color:white;
}

/* Prediction Box */

.result-box{
    padding:20px;
    border-radius:15px;
    text-align:center;
    font-size:24px;
    font-weight:bold;
    margin-top:20px;
}

</style>
""", unsafe_allow_html=True)

# TITLE


st.markdown(
    "<div class='main-title'>Purchase Prediction</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub-title'>Binary Classification using Logistic Regression</div>",
    unsafe_allow_html=True
)


# DATASET


data = {
    "Salary":[15000,20000,25000,30000,35000,
              40000,45000,50000,55000,60000,
              65000,70000,75000,80000,85000],

    "Purchased":[0,0,0,1,0,
                 1,0,1,1,0,
                 1,1,0,1,1]
}

df = pd.DataFrame(data)


# MODEL TRAINING


X = df[["Salary"]]
y = df["Purchased"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

# USER INPUT


st.subheader("Enter Customer Salary")

salary = st.slider(
    "Salary",
    min_value=10000,
    max_value=100000,
    value=40000,
    step=1000
)


# PREDICTION

if st.button("Predict Purchase"):

    prediction = model.predict([[salary]])[0]

    probabilities = model.predict_proba([[salary]])[0]

    purchase_prob = probabilities[1]
    not_purchase_prob = probabilities[0]

    if prediction == 1:

        confidence = purchase_prob

        st.markdown(f"""
        <div class='result-box'
        style='background-color:#d4edda;
        color:#155724;'>

        ✅ Customer is likely to PURCHASE

        <br><br>

        Confidence : {confidence:.2%}

        </div>
        """, unsafe_allow_html=True)

    else:

        confidence = not_purchase_prob

        st.markdown(f"""
        <div class='result-box'
        style='background-color:#f8d7da;
        color:#721c24;'>

        ❌ Customer is NOT likely to purchase

        <br><br>

        Confidence : {confidence:.2%}

        </div>
        """, unsafe_allow_html=True)


# VISUALIZATIONS


st.markdown("---")

st.subheader("Dataset Visualizations")


# SCATTER PLOT


fig1, ax1 = plt.subplots(figsize=(8,5))

sns.scatterplot(
    data=df,
    x="Salary",
    y="Purchased",
    hue="Purchased",
    palette=["#ff6b6b", "#4a90e2"],
    s=150
)

plt.title("Salary vs Purchased")
plt.yticks([0,1])

st.pyplot(fig1)

# COUNT PLOT


fig2, ax2 = plt.subplots(figsize=(6,4))

sns.countplot(
    data=df,
    x="Purchased",
    palette=["#ff6b6b", "#4a90e2"]
)

plt.title("Purchase Distribution")

st.pyplot(fig2)


# MODEL PERFORMANCE


st.markdown("---")

st.subheader("Model Performance")

pred = model.predict(X_test)

accuracy = accuracy_score(y_test, pred)

st.success(f"Model Accuracy : {accuracy:.2%}")

# CONFUSION MATRIX


cm = confusion_matrix(y_test, pred)

fig3, ax3 = plt.subplots(figsize=(5,4))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

st.pyplot(fig3)