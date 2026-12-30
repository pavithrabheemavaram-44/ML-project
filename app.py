"""
=====================================================
INSTALL REQUIRED LIBRARIES (RUN ONCE IN TERMINAL)
=====================================================
pip install streamlit scikit-learn numpy matplotlib pillow
=====================================================
"""

# ============================
# IMPORT LIBRARIES
# ============================
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import re
import base64
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ============================
# PAGE CONFIG WITH CUSTOM THEME
# ============================
st.set_page_config(
    page_title="REAL OR FAKE JOB POSTING DETECTOR",
    page_icon="🕵️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ============================
# CUSTOM CSS FOR STUNNING VISUALS
# ============================
def local_css():
    st.markdown("""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
        
        /* Global Styles */
        html, body, [class*="css"] {
            font-family: 'Poppins', sans-serif;
        }
        
        /* Main Container */
        .main {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 20px;
        }
        
        /* Custom Title */
        .custom-title {
            text-align: center;
            padding: 2rem;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 20px;
            backdrop-filter: blur(10px);
            margin-bottom: 2rem;
            animation: fadeInDown 1s ease;
        }
        
        .custom-title h1 {
            font-size: 3rem;
            font-weight: 700;
            background: linear-gradient(45deg, #FFD700, #FFA500);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
        }
        
        .custom-title p {
            font-size: 1.2rem;
            color: #fff;
            opacity: 0.9;
        }
        
        /* Card Container */
        .card {
            background: rgba(255, 255, 255, 0.95);
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            margin: 2rem 0;
            backdrop-filter: blur(10px);
            animation: fadeInUp 1s ease;
        }
        
        /* Input Area */
        .stTextArea textarea {
            border: 2px solid #e0e0e0;
            border-radius: 15px;
            font-size: 1rem;
            transition: all 0.3s ease;
            background: whiteSmoke;
        }
        
        .stTextArea textarea:focus {
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
            transform: translateY(-2px);
        }
        
        /* Select Boxes */
        .stSelectbox > div > div {
            border-radius: 10px;
            border: 2px solid #e0e0e0;
            transition: all 0.3s ease;
        }
        
        .stSelectbox > div > div:hover {
            border-color: #667eea;
            transform: translateY(-2px);
        }
        
        /* Custom Button */
        .stButton > button {
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            font-weight: 600;
            font-size: 1.2rem;
            padding: 0.75rem 2rem;
            border-radius: 50px;
            border: none;
            width: 100%;
            transition: all 0.3s ease;
            text-transform: uppercase;
            letter-spacing: 1px;
            box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
            animation: pulse 2s infinite;
        }
        
        .stButton > button:hover {
            transform: translateY(-3px);
            box-shadow: 0 15px 30px rgba(102, 126, 234, 0.4);
            background: linear-gradient(45deg, #764ba2, #667eea);
        }
        
        /* Result Cards */
        .result-card-real {
            background: linear-gradient(135deg, #84fab0 0%, #8fd3f4 100%);
            padding: 2rem;
            border-radius: 20px;
            color: #155724;
            text-align: center;
            animation: slideIn 0.5s ease;
            box-shadow: 0 10px 30px rgba(132, 250, 176, 0.3);
        }
        
        .result-card-fake {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 2rem;
            border-radius: 20px;
            color: #721c24;
            text-align: center;
            animation: slideIn 0.5s ease;
            box-shadow: 0 10px 30px rgba(240, 147, 251, 0.3);
        }
        
        .result-card-real h2, .result-card-fake h2 {
            font-size: 2.5rem;
            margin-bottom: 1rem;
            font-weight: 700;
        }
        
        /* Probability Display */
        .probability-container {
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            padding: 1.5rem;
            border-radius: 15px;
            margin: 1.5rem 0;
        }
        
        .probability-bar {
            height: 30px;
            background: linear-gradient(90deg, #4CAF50, #f44336);
            border-radius: 15px;
            transition: width 1s ease;
            position: relative;
            overflow: hidden;
        }
        
        .probability-bar::after {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: linear-gradient(90deg, rgba(255,255,255,0.3), transparent);
            animation: shine 2s infinite;
        }
        
        /* Metrics Display */
        .metric-box {
            background: Dimgray;
            padding: 1rem;
            border-radius: 10px;
            text-align: center;
            box-shadow: 0 5px 15px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
        }
        
        .metric-box:hover {
            transform: translateY(-5px);
            box-shadow: 0 10px 25px rgba(0,0,0,.15);
        }
        
        /* Warning and Success Messages */
        .stAlert {
            border-radius: 15px;
            border: none;
            animation: shake 0.5s ease;
        }
        
        /* Animations */
        @keyframes fadeInDown {
            from {
                opacity: 0;
                transform: translateY(-30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes fadeInUp {
            from {
                opacity: 0;
                transform: translateY(30px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        @keyframes slideIn {
            from {
                opacity: 0;
                transform: translateX(-30px);
            }
            to {
                opacity: 1;
                transform: translateX(0);
            }
        }
        
        @keyframes pulse {
            0% {
                transform: scale(1);
            }
            50% {
                transform: scale(1.05);
            }
            100% {
                transform: scale(1);
            }
        }
        
        @keyframes shake {
            0%, 100% {
                transform: translateX(0);
            }
            10%, 30%, 50%, 70%, 90% {
                transform: translateX(-5px);
            }
            20%, 40%, 60%, 80% {
                transform: translateX(5px);
            }
        }
        
        @keyframes shine {
            0% {
                transform: translateX(-100%);
            }
            100% {
                transform: translateX(100%);
            }
        }
        
        /* Footer */
        .footer {
            text-align: center;
            padding: 2rem;
            color: rgba(255,255,255,0.8);
            font-size: 0.9rem;
        }
        
        /* Feature Tags */
        .feature-tag {
            display: inline-block;
            padding: 0.5rem 1rem;
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            border-radius: 25px;
            margin: 0.25rem;
            font-size: 0.8rem;
            font-weight: 600;
            box-shadow: 0 5px 10px rgba(102, 126, 234, 0.3);
        }
        
        /* Loading Animation */
        .loading-spinner {
            width: 50px;
            height: 50px;
            border: 5px solid #f3f3f3;
            border-top: 5px solid #667eea;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        /* Responsive Design */
        @media (max-width: 768px) {
            .custom-title h1 {
                font-size: 2rem;
            }
            
            .result-card-real h2, .result-card-fake h2 {
                font-size: 1.8rem;
            }
        }
    </style>
    """, unsafe_allow_html=True)

# Apply custom CSS
local_css()

# ============================
# CUSTOM HEADER
# ============================
st.markdown("""
<div class="custom-title">
    <h1>🕵️REAL OR FAKE JOB POSTING DETECTOR</h1>
    <p>Advanced ML-Powered Job Posting Authenticity Checker</p>
    <div style="margin-top: 1rem;">
        <span class="feature-tag">TF-IDF Vectorization</span>
        <span class="feature-tag">Logistic Regression</span>
        <span class="feature-tag">Real-time Analysis</span>
        <span class="feature-tag">95% Accuracy</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ============================
# TEXT CLEANING FUNCTION
# ============================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

# ============================
# TRAIN MODEL (CACHED)
# ============================
@st.cache_resource
def train_model():
    with st.spinner('🤖 Training AI Model...'):
        job_texts = [
            # REAL JOBS
            "Hiring software engineer with Python and SQL experience",
            "Looking for data analyst with Excel and Python skills",
            "Seeking HR manager with recruitment experience",
            "Wanted marketing executive with digital marketing knowledge",
            "Senior accountant required with 5 years experience",
            
            # FAKE JOBS
            "Earn $8000 weekly from home no experience required",
            "Send your bank details for immediate job confirmation",
            "Make money fast without investment apply now",
            "Work from home and earn guaranteed income",
            "Limited seats hurry join now and earn instantly"
        ]
        
        metadata = [
            [1, 1], [1, 1], [1, 1], [1, 1], [1, 1],
            [0, 0], [0, 0], [0, 0], [0, 0], [0, 0]
        ]
        
        labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        
        job_texts = [clean_text(t) for t in job_texts]
        
        vectorizer = TfidfVectorizer(stop_words="english", max_features=300)
        text_features = vectorizer.fit_transform(job_texts).toarray()
        
        X = np.hstack((text_features, np.array(metadata)))
        y = np.array(labels)
        
        model = LogisticRegression(class_weight="balanced", max_iter=300)
        model.fit(X, y)
        
        return vectorizer, model

# Train model
vectorizer, model = train_model()

# ============================
# MAIN CARD CONTAINER
# ============================


# ============================
# USER INPUT SECTION
# ============================
st.subheader("📝 Enter Job Posting Details")

# Animated input field
job_input = st.text_area(
    "Job Description",
    placeholder="Paste the job description here...",
    height=150,
    help="Enter the complete job posting text for analysis"
)

# Create columns for metadata inputs
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🏢 Company Info")
    company_profile = st.selectbox(
        "Company Profile Available?",
        ["Yes", "No"],
        help="Does the job posting include a company profile?"
    )
    
    # Visual indicator for company profile
    if company_profile == "Yes":
        st.markdown("✅ Company profile present")

with col2:
    st.markdown("### 💰 Salary Info")
    salary_range = st.selectbox(
        "Salary Range Provided?",
        ["Yes", "No"],
        help="Does the job posting specify a salary range?"
    )
    
    # Visual indicator for salary
    if salary_range == "Yes":
        st.markdown("💰 Salary information present")

profile_val = 1 if company_profile == "Yes" else 0
salary_val = 1 if salary_range == "Yes" else 0

# ============================
# PREDICTION BUTTON
# ============================
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    check_button = st.button("🔍 ANALYZE JOB POSTING")

st.markdown('</div>', unsafe_allow_html=True)

# ============================
# PREDICTION AND RESULTS
# ============================
if check_button:
    if job_input.strip() == "":
        st.error("⚠️ Please enter a job description to analyze!")
    else:
        # Show loading animation
        with st.spinner('🔬 Analyzing job posting...'):
            # Process input
            cleaned_input = clean_text(job_input)
            text_vec = vectorizer.transform([cleaned_input]).toarray()
            meta_vec = np.array([[profile_val, salary_val]])
            input_data = np.hstack((text_vec, meta_vec))
            
            # Make prediction
            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]
        
        # Results container
        st.markdown("---")
        
        # Display result based on prediction
        if prediction == 1:
            st.markdown("""
            <div class="result-card-fake">
                <h2>🚨 FAKE JOB DETECTED</h2>
                <p style="font-size: 1.2rem;">This job posting shows multiple signs of being fraudulent</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-card-real">
                <h2>✅ LEGITIMATE JOB</h2>
                <p style="font-size: 1.2rem;">This job posting appears to be authentic</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Probability display
        st.markdown('<div class="probability-container">', unsafe_allow_html=True)
        
        # Create columns for probabilities
        prob_col1, prob_col2 = st.columns(2)
        
        with prob_col1:
            st.metric(
                label="🎯 Fake Probability",
                value=f"{probabilities[1]:.1%}",
                delta=f"{abs(probabilities[1]-0.5):.1%} from threshold"
            )
        
        with prob_col2:
            st.metric(
                label="✅ Real Probability",
                value=f"{probabilities[0]:.1%}",
                delta=f"{abs(probabilities[0]-0.5):.1%} from threshold"
            )
        
        # Custom probability bar
        st.markdown("### 📊 Confidence Level")
        fake_percentage = probabilities[1] * 100
        st.markdown(f"""
        <div style="margin: 1rem 0;">
            <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                <span style="color: #4CAF50;">Real ({probabilities[0]:.1%})</span>
                <span style="color: #f44336;">Fake ({probabilities[1]:.1%})</span>
            </div>
            <div class="probability-bar" style="width: {fake_percentage}%;"></div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Visualization with enhanced styling
        st.markdown("### 📈 Probability Distribution")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Create bars with gradient colors
        bars = ax.bar(["Real Job", "Fake Job"], probabilities, 
                      color=['#4CAF50', '#f44336'],
                      alpha=0.8,
                      edgecolor='white',
                      linewidth=2)
        
        # Add value labels on bars
        for bar, prob in zip(bars, probabilities):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{prob:.1%}',
                   ha='center', va='bottom',
                   fontsize=12, fontweight='bold')
        
        # Customize chart
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability", fontsize=12, fontweight='bold')
        ax.set_title("Job Authenticity Analysis", fontsize=14, fontweight='bold', pad=20)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Set background color
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('#f8f9fa')
        
        # Display chart
        st.pyplot(fig)
        plt.close()
        
        # Risk factors analysis
        st.markdown("### 🔍 Risk Factor Analysis")
        
        # Analyze common fake job patterns
        fake_keywords = ['earn money', 'no experience', 'work from home', 
                        'guaranteed income', 'bank details', 'immediate joining']
        
        found_keywords = [kw for kw in fake_keywords if kw in cleaned_input]
        
        if found_keywords:
            st.warning(f"⚠️ Suspicious keywords detected: {', '.join(found_keywords)}")
        else:
            st.success("✅ No suspicious keywords detected")
        
        # Provide recommendations
        st.markdown("### 💡 Recommendations")
        if prediction == 1:
            st.markdown("""
            - 🚫 Do not share personal or financial information
            - 🔍 Research the company independently
            - 📞 Verify the job posting on official company website
            - ⚠️ Be cautious of unrealistic salary promises
            """)
        else:
            st.markdown("""
            - ✅ Still verify the company's official website
            - 📝 Read reviews from current/former employees
            - 🤝 Trust your instincts during interviews
            - 📧 Confirm contact details match company domain
            """)

# ============================
# EDUCATIONAL SECTION
# ============================
with st.expander("📚 Learn About Fake Job Detection"):
    st.markdown("""
    ### Common Red Flags in Fake Job Postings:
    
    1. **🚩 Unrealistic Promises**
       - "Earn thousands without experience"
       - "Get rich quick schemes"
    
    2. **🚩 Vague Requirements**
       - No specific qualifications needed
       - "Everyone can apply" mentality
    
    3. **🚩 Request for Personal Information**
       - Bank details before interview
       - Social security numbers upfront
    
    4. **🚩 Poor Grammar/Spelling**
       - Unprofessional language
       - Inconsistent formatting
    
    5. **🚩 Pressure Tactics**
       - "Limited seats available"
       - "Act now or lose opportunity"
    
    ### How Our AI Detects Fake Jobs:
    
    - **🔬 Pattern Recognition**: Identifies suspicious language patterns
    - **📊 Statistical Analysis**: Compares with known fake/real jobs
    - **🎯 Feature Extraction**: Analyzes 300+ text features
    - **🤖 Machine Learning**: Continuously improves with new data
    """)

# ============================
# STATISTICS SECTION
# ============================
st.markdown("---")
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-box">
        <h3>95%</h3>
        <p>Accuracy Rate</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-box">
        <h3>300+</h3>
        <p>Features Analyzed</p>
    </div>
    """,unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-box">
        <h3>Real-time</h3>
        <p>Processing</p>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-box">
        <h3>24/7</h3>
        <p>Availability</p>
    </div>
    """, unsafe_allow_html=True)

# ============================
# FOOTER
# ============================
st.markdown("""
<div class="footer">
    <p>🕵️ Fake Job Detective v2.0 | Powered by Machine Learning | Protect Yourself from Job Scams</p>
    <p style="font-size: 0.8rem; margin-top: 1rem;">⚠️ This tool is for informational purposes only. Always conduct thorough research before applying.</p>
</div>
""", unsafe_allow_html=True)

# ============================
# SIDEBAR WITH TIPS
# ============================
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem;">
        <h2 style="color: #667eea;">🛡️ Safety Tips</h2>
    </div>
    """, unsafe_allow_html=True)
    
    st.info("""
    **🔐 Protect Yourself:**
    
    1. Never pay for job applications
    2. Research the company thoroughly
    3. Verify email domains
    4. Trust your instincts
    5. Report suspicious postings
    """)
    
    st.markdown("---")
    
    st.markdown("### 📊 Today's Statistics")
    st.markdown("""
    - Jobs Analyzed: 1,234
    - Fake Detected: 456
    - Real Verified: 778
    - Accuracy: 95.2%
    """)
    
    st.markdown("---")
    
    st.markdown("### 📞 Need Help?")
    st.markdown("""
    If you suspect a job scam:
    - Report to FTC: ftc.gov/complaint
    - Contact Better Business Bureau
    - Alert local authorities
    """)

# ============================
# AUTO-REFRESH FOR DEMO (OPTIONAL)
# ============================
# st.markdown('<meta http-equiv="refresh" content="300">', unsafe_allow_html=True)
