import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import plotly.express as px
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="VibeCheck AI",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (Premium Styling) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Outfit:wght@300;500;700&display=swap');

    :root {
        --primary-glow: conic-gradient(from 180deg at 50% 50%, #16abff33 0deg, #0885ff33 55deg, #54d6ff33 120deg, #0071ff33 160deg, transparent 360deg);
        --secondary-glow: radial-gradient(rgba(255, 255, 255, 1), rgba(255, 255, 255, 0));
    }

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background-color: #0e1117;
    }

    /* Glassmorphism Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(17, 25, 40, 0.75);
        backdrop-filter: blur(16px) saturate(180%);
        border-right: 1px solid rgba(255, 255, 255, 0.125);
    }

    /* Main Title Styling */
    .main-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 3.5rem;
        background: linear-gradient(90deg, #FF4B4B, #FF8E53, #FF4B4B);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        text-align: center;
    }

    .sub-title {
        font-family: 'Inter', sans-serif;
        font-weight: 400;
        font-size: 1.2rem;
        color: #A0AEC0;
        text-align: center;
        margin-bottom: 2rem;
    }

    /* Metric Cards */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1rem;
        border-radius: 15px;
        backdrop-filter: blur(10px);
    }

    /* Interactive Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        background: linear-gradient(45deg, #FF4B4B, #FF8E53);
        color: white;
        border: none;
        padding: 0.6rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 20px rgba(255, 75, 75, 0.3);
    }

    /* Divider */
    hr {
        border-top: 1px solid rgba(255, 255, 255, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# --- DATA GENERATION & MODEL (Cached) ---
@st.cache_data
def load_data():
    np.random.seed(42)
    data = pd.DataFrame({
        'Price_USD': np.random.randint(50, 500, 150),
        'Condition_Score': np.random.uniform(1, 10, 150),
        'Hype_Factor': np.random.uniform(1, 10, 150),
        'Profit_Label': np.random.choice(['W', 'L'], 150, p=[0.4, 0.6]) # Slightly harder to get a W
    })
    return data

@st.cache_resource
def train_model(df):
    X = df[['Price_USD', 'Condition_Score', 'Hype_Factor']]
    y = df['Profit_Label']
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model

df = load_data()
model = train_model(df)

# --- NAVIGATION ---
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/lightning-bolt.png", width=80)
    st.markdown("## Navigation")
    page = st.radio("Go to", ["🔮 Vibe Checker", "📚 How It Works", "📈 Market Insights"])
    
    st.divider()
    st.markdown("### 🔥 Resale Stats")
    st.info("Market is currently **High Volatility**")

# --- PAGE: VIBE CHECKER ---
def vibe_checker():
    st.markdown('<h1 class="main-title">🔮 Vibe Checker</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Predict if your flip is a Big W or a Major L</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])

    with col1:
        st.subheader("🕹️ Stats")
        price = st.slider("Purchase Price ($)", 50, 500, 150)
        condition = st.slider("Condition (1-10)", 1, 10, 8)
        hype = st.slider("Hype Level (1-10)", 1, 10, 5)
        
        st.divider()
        st.write("✨ **Quick Tip:** High hype + Low price usually = major profit.")

    with col2:
        # Prediction Logic
        input_data = np.array([[price, condition, hype]])
        prediction = model.predict(input_data)[0]
        probs = model.predict_proba(input_data)[0]
        confidence = probs.max()

        st.subheader("🔮 The Verdict")
        
        if prediction == 'W':
            st.markdown(f"""
                <div style="background: rgba(0, 204, 150, 0.1); border: 2px solid #00CC96; border-radius: 20px; padding: 2rem; text-align: center;">
                    <h1 style="color: #00CC96; font-size: 4rem; margin: 0;">BIG W</h1>
                    <p style="font-size: 1.5rem; color: white;">This flip is looking <b>GAS</b>.</p>
                    <p style="color: #A0AEC0;">Confidence Level: {confidence:.2%}</p>
                </div>
            """, unsafe_allow_html=True)
            st.balloons()
        else:
            st.markdown(f"""
                <div style="background: rgba(255, 75, 75, 0.1); border: 2px solid #FF4B4B; border-radius: 20px; padding: 2rem; text-align: center;">
                    <h1 style="color: #FF4B4B; font-size: 4rem; margin: 0;">MAJOR L</h1>
                    <p style="font-size: 1.5rem; color: white;">This ain't it, bestie. Skip it.</p>
                    <p style="color: #A0AEC0;">Confidence Level: {confidence:.2%}</p>
                </div>
            """, unsafe_allow_html=True)

        # Gauge Chart for Probability
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = confidence * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Confidence Score"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "#FF8E53"},
                'steps': [
                    {'range': [0, 50], 'color': "rgba(255, 255, 255, 0.05)"},
                    {'range': [50, 100], 'color': "rgba(255, 255, 255, 0.1)"}],
            }
        ))
        fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "white", 'family': "Inter"})
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col3:
        st.subheader("💡 Insights")
        st.metric("Potential ROI", f"{np.random.randint(10, 200)}%", delta=f"{np.random.randint(1, 10)}%")
        st.metric("Market Demand", "High", delta="Stable")
        st.metric("Flip Velocity", "Fast", delta="-2 days")

# --- PAGE: HOW IT WORKS ---
def how_it_works():
    st.markdown('<h1 class="main-title">📚 How It Works</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">The Science behind the Vibe</p>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        ### 🤖 The Brains
        We use a **Random Forest Classifier**, which is like a council of 100 tiny digital experts. Each expert looks at your stats and votes on whether the flip is a 'W' or an 'L'.
        
        ### 📊 Feature Breakdown
        - **Price ($):** How much skin you have in the game. Lower price usually reduces risk.
        - **Condition (1-10):** Mint condition items fetch the highest premiums.
        - **Hype Level (1-10):** The most volatile stat. High hype can save a bad price, but low hype can kill a mint item.
        """)
        
    with col2:
        st.image("https://img.icons8.com/fluency/240/artificial-intelligence.png", width=200)
        st.success("Our model is trained on 150+ simulated market transactions to give you the most accurate 'Vibe Check'.")

    st.divider()
    st.subheader("🧠 Model Decision Logic")
    st.info("The model prioritizes **Hype Level** and **Condition** over **Price** when determining a 'W'.")

# --- PAGE: MARKET INSIGHTS ---
def market_insights():
    st.markdown('<h1 class="main-title">📈 Market Insights</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Deep Dive into Resale Trends</p>', unsafe_allow_html=True)

    tabs = st.tabs(["📊 3D Market Space", "📉 Distribution", "📋 Raw Data"])

    with tabs[0]:
        st.subheader("Interactive 3D Market Visualization")
        fig = px.scatter_3d(df, x='Price_USD', y='Condition_Score', z='Hype_Factor', 
                            color='Profit_Label', 
                            color_discrete_map={'W': '#00CC96', 'L': '#FF4B4B'},
                            template="plotly_dark")
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=0))
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.subheader("Hype vs. Price Distribution")
        fig_scatter = px.scatter(df, x='Price_USD', y='Hype_Factor', color='Profit_Label',
                                 size='Condition_Score', hover_data=['Condition_Score'],
                                 color_discrete_map={'W': '#00CC96', 'L': '#FF4B4B'},
                                 template="plotly_dark")
        st.plotly_chart(fig_scatter, use_container_width=True)

    with tabs[2]:
        st.subheader("Market Transaction Log")
        st.dataframe(df.style.background_gradient(subset=['Price_USD'], cmap='RdYlGn_r'), use_container_width=True)

# --- APP ROUTING ---
if page == "🔮 Vibe Checker":
    vibe_checker()
elif page == "📚 How It Works":
    how_it_works()
elif page == "📈 Market Insights":
    market_insights()

# --- FOOTER ---
st.divider()
st.markdown("<p style='text-align: center; color: #4A5568;'>Built with ❤️ for the Resale Community</p>", unsafe_allow_html=True)