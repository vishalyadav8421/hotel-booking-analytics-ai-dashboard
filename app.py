import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# --- 1. PAGE SETTINGS ---
st.set_page_config(page_title="Hotel BI Pro Max", layout="wide", page_icon="🏢")

# Custom CSS for a clean Corporate Look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { border-radius: 15px; background-color: white; border: 1px solid #dee2e6; padding: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
    h1, h2, h3 { color: #1e3d59; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; }
    .stTabs [data-baseweb="tab"] { height: 50px; white-space: pre-wrap; background-color: #f1f1f1; border-radius: 4px 4px 0px 0px; gap: 1px; padding-left: 10px; padding-right: 10px; }
    .stTabs [aria-selected="true"] { background-color: #1e3d59; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. DATA ENGINE (Loading & Cleaning) ---
@st.cache_data
def load_and_process(file=None):
    df = pd.read_csv(file if file else 'Hotel_bookings_final.csv')
    # Standardize Dates
    date_cols = ['booking_date', 'check_in_date', 'check_out_date', 'travel_date']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')
    
    # Feature Engineering
    df['lead_time'] = (df['travel_date'] - df['booking_date']).dt.days
    df['profit'] = df['selling_price'] - df['costprice']
    df['booking_weekday'] = df['booking_date'].dt.day_name()
    df['month'] = df['booking_date'].dt.month_name()
    return df

# --- 3. SIDEBAR & FILTERS ---
st.sidebar.title("🏨 Admin Console")
uploaded_file = st.sidebar.file_uploader("Upload custom CSV", type="csv")
df_raw = load_and_process(uploaded_file)

st.sidebar.divider()
st.sidebar.subheader("Global Filters")
city_list = df_raw['city'].unique()
selected_cities = st.sidebar.multiselect("Select Cities", options=city_list, default=city_list)
star_range = st.sidebar.slider("Hotel Rating", 1, 5, (1, 5))
channels = st.sidebar.multiselect("Booking Channels", options=df_raw['booking_channel'].unique(), default=df_raw['booking_channel'].unique())

# Filtered Data
df = df_raw[(df_raw['city'].isin(selected_cities)) & 
            (df_raw['star_rating'].between(star_range[0], star_range[1])) &
            (df_raw['booking_channel'].isin(channels))]

# --- 4. HEADER & KPIs ---
st.title("🏢 Hotel Booking Analytics & AI Cancellation Risk Dashboard")
st.markdown(f"Created for TravClan Bussiness Analyst Assisment by Vishal Yadav")
st.markdown(f"**Interactive Dashboard:** Move your mouse over any chart to see detailed values. Filters are applied across all tabs.")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Gross Revenue", f"${df['selling_price'].sum()/1e6:.2f}M")
k2.metric("Total Profit", f"${df['profit'].sum()/1e6:.2f}M")
k3.metric("Avg Lead Time", f"{df['lead_time'].mean():.0f} Days")
can_rate = (df['booking_status'] == 'Cancelled').mean() * 100
k4.metric("Cancellation Rate", f"{can_rate:.1f}%", delta="High Risk" if can_rate > 20 else "Normal", delta_color="inverse")
k5.metric("Total Records", f"{len(df):,}")

# --- 5. INTERACTIVE TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Executive View", 
    "💰 Financial Analysis", 
    "🔬 Cancellation Deep-Dive", 
    "🤖 AI Risk Predictor", 
    "📁 Data & Search"
])

# --- TAB 1: EXECUTIVE VIEW (Market Dynamics) ---
with tab1:
    st.subheader("Market & Volume Dynamics")
    row1_c1, row1_c2 = st.columns(2)
    
    with row1_c1:
        st.write("**1. Channel Market Share**")
        fig1 = px.pie(df, names='booking_channel', hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
        st.plotly_chart(fig1, use_container_width=True)
        
        st.write("**2. Stay Type Distribution**")
        fig2 = px.pie(df, names='stay_type', hole=0.4, color_discrete_sequence=px.colors.qualitative.Safe)
        st.plotly_chart(fig2, use_container_width=True)

    with row1_c2:
        st.write("**3. Monthly Revenue Stream**")
        months_order = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
        monthly_df = df.groupby('month')['selling_price'].sum().reindex(months_order).reset_index().dropna()
        fig3 = px.line(monthly_df, x='month', y='selling_price', markers=True, template="plotly_white")
        st.plotly_chart(fig3, use_container_width=True)

        st.write("**4. Weekly Booking Pattern**")
        week_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        week_df = df['booking_weekday'].value_counts().reindex(week_order).reset_index()
        fig4 = px.bar(week_df, x='booking_weekday', y='count', color='count', color_continuous_scale='Blues')
        st.plotly_chart(fig4, use_container_width=True)

    st.write("**5. Coupon Impact on Booking Volume**")
    fig5 = px.histogram(df, x='Coupon USed?', color='booking_status', barmode='group', color_discrete_sequence=['#2ecc71', '#e74c3c', '#3498db'])
    st.plotly_chart(fig5, use_container_width=True)

# --- TAB 2: FINANCIAL ANALYSIS (Profitability) ---
with tab2:
    st.subheader("Profitability & Pricing Insights")
    row2_c1, row2_c2 = st.columns(2)
    
    with row2_c1:
        st.write("**1. Total Profit by City**")
        city_prof = df.groupby('city')['profit'].sum().reset_index().sort_values('profit')
        fig6 = px.bar(city_prof, x='profit', y='city', orientation='h', color='profit', color_continuous_scale='Greens')
        st.plotly_chart(fig6, use_container_width=True)

        st.write("**2. Profit Distribution by Room Type**")
        fig7 = px.box(df, x='room_type', y='profit', color='room_type')
        st.plotly_chart(fig7, use_container_width=True)

    with row2_c2:
        st.write("**3. Markup vs Selling Price Correlation**")
        fig8 = px.scatter(df.sample(min(2000, len(df))), x='markup', y='selling_price', color='booking_status', opacity=0.5, hover_data=['city'])
        st.plotly_chart(fig8, use_container_width=True)

        st.write("**4. Profit Stability by Stay Type**")
        fig9 = px.violin(df, x='stay_type', y='profit', color='stay_type', box=True)
        st.plotly_chart(fig9, use_container_width=True)

    st.write("**5. Revenue Contribution by Hotel Star Rating**")
    star_rev = df.groupby('star_rating')['selling_price'].sum().reset_index()
    fig10 = px.bar(star_rev, x='star_rating', y='selling_price', color='selling_price')
    st.plotly_chart(fig10, use_container_width=True)

# --- TAB 3: CANCELLATION DEEP-DIVE ---
with tab3:
    st.subheader("Risk & Pattern Investigation")
    row3_c1, row3_c2 = st.columns(2)
    
    with row3_c1:
        st.write("**1. Lead Time Risk Density**")
        fig11 = px.histogram(df, x='lead_time', color='booking_status', marginal='box', barmode='overlay')
        st.plotly_chart(fig11, use_container_width=True)

        st.write("**2. Cancellation Rate by Booking Channel**")
        chan_risk = df.groupby('booking_channel')['booking_status'].apply(lambda x: (x=='Cancelled').mean()*100).reset_index()
        fig12 = px.bar(chan_risk, x='booking_channel', y='booking_status', labels={'booking_status':'Cancel Rate %'}, color='booking_status', color_continuous_scale='Reds')
        st.plotly_chart(fig12, use_container_width=True)

    with row3_c2:
        st.write("**3. Cancellation % by Star Rating**")
        star_risk = pd.crosstab(df['star_rating'], df['booking_status'], normalize='index').reset_index()
        fig13 = px.bar(star_risk, x='star_rating', y=['Confirmed', 'Cancelled', 'Failed'], barmode='stack')
        st.plotly_chart(fig13, use_container_width=True)

        st.write("**4. Booking Value vs Cancellation Impact**")
        fig14 = px.box(df, x='booking_status', y='booking_value', color='booking_status', notched=True)
        st.plotly_chart(fig14, use_container_width=True)

    st.write("**5. Payment Method Risk Profile**")
    pay_risk = pd.crosstab(df['payment_method'], df['booking_status']).reset_index()
    fig15 = px.bar(pay_risk, x='payment_method', y=['Confirmed', 'Cancelled', 'Failed'], barmode='group')
    st.plotly_chart(fig15, use_container_width=True)

# --- TAB 4: AI RISK PREDICTOR & STRATEGY ---
with tab4:
    st.subheader("🤖 AI Predictive Analysis & Strategy Generator")
    
    # SYSTEM LOGIC NOTES
    with st.expander("📌 OBSERVATION LOGIC: How the AI identifies Risk", expanded=True):
        st.markdown("""
        The Random Forest model looks for **combinations (patterns)** in data.
        - **Red Zone (High Risk):** Value > $30k | Lead Time > 45 Days | Star Rating < 3.
        - **Safe Zone (Low Risk):** Value < $10k | Lead Time < 10 Days | Star Rating > 4.
        
        *Try these "High Risk" values to see the model in action: **Value: 35000, Markup: 9500, Lead Time: 50, Stars: 2***
        """)

    with st.form("ai_strategy_form"):
        col_x1, col_x2, col_x3, col_x4 = st.columns(4)
        v = col_x1.number_input("Booking Value ($)", value=32000)
        m = col_x2.number_input("Markup ($)", value=8500)
        l = col_x3.slider("Lead Time (Days)", 0, 150, 60)
        s = col_x4.select_slider("Hotel Star Rating", options=[1,2,3,4,5], value=2)
        submit = st.form_submit_button("🚀 Run AI Scan & Suggest Strategy")

    if submit:
        # ML Logic
        ml_data = df_raw[['booking_value', 'markup', 'lead_time', 'star_rating', 'booking_status']].dropna()
        le = LabelEncoder()
        ml_data['booking_status'] = le.fit_transform(ml_data['booking_status'])
        
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model.fit(ml_data.drop('booking_status', axis=1), ml_data['booking_status'])
        
        prediction_code = rf_model.predict([[v, m, l, s]])
        result_label = le.inverse_transform(prediction_code)[0]

        st.divider()
        res_col1, res_col2 = st.columns([1, 2])
        
        with res_col1:
            if result_label == 'Cancelled':
                st.error(f"### Result: {result_label}")
                st.subheader("🛠️ Mitigation Strategy")
                # Strategy Logic
                discount = "5%"
                if l > 45 and v > 25000: discount = "15% (Early Bird Discount)"
                elif v > 20000: discount = "10% (Loyalty Offer)"
                
                st.warning(f"**Action:** Offer a **{discount}** if they pay 50% upfront within 24 hours.")
                st.info("Reason: Combination of high value and long lead time increases 'Buyer Remorse' risk.")
            else:
                st.success(f"### Result: {result_label}")
                st.balloons()
                st.write("Pattern indicates a safe booking. No special discount required.")

        with res_col2:
            st.write("**AI Logic (Feature Importance)**")
            feat_imp = pd.Series(rf_model.feature_importances_, index=['Value', 'Markup', 'Lead Time', 'Stars']).sort_values()
            fig_imp = px.bar(feat_imp, orientation='h', labels={'index':'Feature', 'value':'Weight'}, color=feat_imp, color_continuous_scale='Viridis')
            fig_imp.update_layout(height=300)
            st.plotly_chart(fig_imp, use_container_width=True)

# --- TAB 5: DATA REPOSITORY ---
with tab5:
    st.subheader("Search & Export Repository")
    search_q = st.text_input("🔍 Search by City, Property ID or Customer ID")
    
    # Search logic
    if search_q:
        search_results = df[df.apply(lambda row: search_q.lower() in str(row).lower(), axis=1)]
    else:
        search_results = df.head(100)
    
    st.dataframe(search_results, use_container_width=True)
    
    # Download button
    csv_data = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Current Filtered Data (CSV)",
        data=csv_data,
        file_name='hotel_filtered_analysis.csv',
        mime='text/csv')

   