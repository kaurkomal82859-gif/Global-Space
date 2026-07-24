import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Global Space Exploration Dashboard",
    page_icon="🚀",
    layout="wide"
)

# Set plot style globally for Matplotlib / Seaborn
sns.set_theme(style="whitegrid")

# ---------------------------------------------------------
# Data Loading & Caching Function
# ---------------------------------------------------------
@st.cache_data
def load_data():
    # Load dataset automatically
    df = pd.read_csv("Global_Space_Exploration_Dataset.csv")
    return df

# Load initial dataframe
df_raw = load_data()

# ---------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------
st.sidebar.title("🚀 Navigation")
menu = st.sidebar.radio(
    "Go to Page:",
    [
        "Home",
        "Dataset Preview",
        "Data Cleaning",
        "Exploratory Data Analysis (EDA)",
        "Visualizations",
        "Correlation Heatmap",
        "3D Interactive Plot",
        "Conclusion"
    ]
)

st.sidebar.markdown("---")
st.sidebar.title("🔍 Data Filters")

# Sidebar Filter: Country
all_countries = sorted(df_raw["Country"].dropna().unique())
selected_countries = st.sidebar.multiselect(
    "Select Country:",
    options=all_countries,
    default=all_countries
)

# Sidebar Filter: Mission Type
all_mission_types = sorted(df_raw["Mission Type"].dropna().unique())
selected_mission_types = st.sidebar.multiselect(
    "Select Mission Type:",
    options=all_mission_types,
    default=all_mission_types
)

# Sidebar Filter: Year Range
min_year = int(df_raw["Year"].min())
max_year = int(df_raw["Year"].max())
selected_years = st.sidebar.slider(
    "Select Year Range:",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year)
)

# Sidebar Filter: Technology Used (Agency / Tech filter)
all_tech = sorted(df_raw["Technology Used"].dropna().unique())
selected_tech = st.sidebar.multiselect(
    "Select Technology Used:",
    options=all_tech,
    default=all_tech
)

# Filter Dataset Based on Sidebar Selections
filtered_df = df_raw[
    (df_raw["Country"].isin(selected_countries)) &
    (df_raw["Mission Type"].isin(selected_mission_types)) &
    (df_raw["Year"].between(selected_years[0], selected_years[1])) &
    (df_raw["Technology Used"].isin(selected_tech))
]

# ---------------------------------------------------------
# Page 1: Home
# ---------------------------------------------------------
if menu == "Home":
    st.title("🌍 Global Space Exploration Data Analysis Dashboard 🛰️")
    st.markdown("""
    Welcome to the **Global Space Exploration Data Analysis Dashboard**!
    
    This application analyzes global space exploration missions conducted between **2000 and 2025** using Data Science techniques. 
    It explores key trends, mission budgets 💰, success rates ✅, mission durations ⏳, participating countries 🌎, and technologies used 🛰️.

    ---
    ### 📌 Key Dashboard Features
    * **Dataset Preview & Statistics**: Explore raw records, dimensions, missing values, and summary stats.
    * **Data Preprocessing**: Verification of missing values, duplicate checks, and cleaning integrity.
    * **Exploratory Data Analysis (EDA)**: Mission distributions, technology usage, environmental impacts, and budget trends.
    * **Interactive Visualizations**: High-quality Matplotlib, Seaborn, and Plotly interactive plots.
    * **Correlation Heatmap**: Inspect relationships among numeric parameters.
    * **3D Interactive Exploration**: Interactive scatter plotting with full 3D rotation, zoom, and hover capabilities.
    * **Cleaned Dataset Export**: Filter and download processed space mission data.
    """)
    
    # Overview Metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Missions (Filtered)", f"{len(filtered_df):,}")
    col2.metric("Avg Budget ($B)", f"${filtered_df['Budget (in Billion $)'].mean():.2f}B" if not filtered_df.empty else "$0")
    col3.metric("Avg Success Rate", f"{filtered_df['Success Rate (%)'].mean():.2f}%" if not filtered_df.empty else "0%")
    col4.metric("Avg Duration (Days)", f"{filtered_df['Duration (in Days)'].mean():.1f}" if not filtered_df.empty else "0")

# ---------------------------------------------------------
# Page 2: Dataset Preview
# ---------------------------------------------------------
elif menu == "Dataset Preview":
    st.title("📊 Dataset Preview & Overview")
    
    st.subheader("1. Dataset Dimensions & Attributes")
    col1, col2 = st.columns(2)
    col1.write(f"**Total Rows:** {filtered_df.shape[0]}")
    col2.write(f"**Total Columns:** {filtered_df.shape[1]}")
    
    st.markdown("#### Column Names & Data Types")
    dtypes_df = pd.DataFrame({
        "Column Name": filtered_df.columns,
        "Data Type": filtered_df.dtypes.astype(str)
    })
    st.dataframe(dtypes_df, use_container_width=True)

    st.subheader("2. Dataset Sample Rows")
    col_head, col_tail = st.tabs(["First 5 Rows", "Last 5 Rows"])
    with col_head:
        st.dataframe(filtered_df.head(5), use_container_width=True)
    with col_tail:
        st.dataframe(filtered_df.tail(5), use_container_width=True)

    st.subheader("3. Statistical Summary")
    st.markdown("##### Numerical Features Summary")
    st.dataframe(filtered_df.describe(), use_container_width=True)
    
    st.markdown("##### Categorical & All Features Summary")
    st.dataframe(filtered_df.describe(include="all"), use_container_width=True)

# ---------------------------------------------------------
# Page 3: Data Cleaning
# ---------------------------------------------------------
elif menu == "Data Cleaning":
    st.title("🧹 Data Preprocessing & Quality Checks")
    
    st.markdown("""
    This section mirrors the preprocessing steps conducted in the source notebook:
    1. Checking for null/missing values across all columns.
    2. Checking for duplicate records.
    3. Memory usage assessment.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Missing Value Summary")
        null_counts = filtered_df.isnull().sum().reset_index()
        null_counts.columns = ["Column", "Missing Count"]
        st.dataframe(null_counts, use_container_width=True)
        if filtered_df.isnull().sum().sum() == 0:
            st.success("✅ No missing values detected in the dataset!")

    with col2:
        st.subheader("Duplicate Record Summary")
        duplicate_count = filtered_df.duplicated().sum()
        st.metric("Total Duplicate Rows", duplicate_count)
        if duplicate_count == 0:
            st.success("✅ No duplicate records found in the dataset!")

    st.subheader("Memory Usage Summary")
    mem_df = filtered_df.memory_usage().reset_index()
    mem_df.columns = ["Column / Index", "Memory Usage (Bytes)"]
    st.dataframe(mem_df, use_container_width=True)
    
    st.markdown("---")
    st.subheader("📥 Download Processed / Filtered Dataset")
    csv_data = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Cleaned Data CSV",
        data=csv_data,
        file_name="Cleaned_Global_Space_Exploration_Dataset.csv",
        mime="text/csv"
    )

# ---------------------------------------------------------
# Page 4: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------
elif menu == "Exploratory Data Analysis (EDA)":
    st.title("🔍 Exploratory Data Analysis (EDA)")

    if filtered_df.empty:
        st.warning("No data available for the current filter settings.")
    else:
        st.subheader("1. Distribution of Numerical Features")
        numeric_cols = filtered_df.select_dtypes(include=np.number).columns.tolist()
        selected_num_col = st.selectbox("Select Numeric Column to View Histogram:", numeric_cols, index=1 if len(numeric_cols) > 1 else 0)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(filtered_df[selected_num_col], kde=True, ax=ax, color="skyblue")
        ax.set_title(f"Distribution of {selected_num_col}", fontsize=14)
        st.pyplot(fig)

        st.subheader("2. Missions Count by Country")
        fig_country = px.bar(
            filtered_df["Country"].value_counts().reset_index(),
            x="Country",
            y="count",
            labels={"count": "Number of Missions"},
            title="Total Missions per Country",
            color="Country"
        )
        st.plotly_chart(fig_country, use_container_width=True)

        st.subheader("3. Missions Distribution by Satellite Type & Environmental Impact")
        col1, col2 = st.columns(2)
        with col1:
            fig_sat = px.pie(
                filtered_df, 
                names="Satellite Type", 
                title="Satellite Type Breakdown",
                hole=0.3
            )
            st.plotly_chart(fig_sat, use_container_width=True)
            
        with col2:
            fig_env = px.pie(
                filtered_df, 
                names="Environmental Impact", 
                title="Environmental Impact Breakdown",
                color_discrete_sequence=px.colors.sequential.RdBu
            )
            st.plotly_chart(fig_env, use_container_width=True)

# ---------------------------------------------------------
# Page 5: Visualizations
# ---------------------------------------------------------
elif menu == "Visualizations":
    st.title("📈 Detailed Visualizations")

    if filtered_df.empty:
        st.warning("No data available for the current filter settings.")
    else:
        st.subheader("1. Annual Space Budget Trend over Time")
        budget_by_year = filtered_df.groupby("Year")["Budget (in Billion $)"].sum().reset_index()
        fig_budget = px.line(
            budget_by_year, 
            x="Year", 
            y="Budget (in Billion $)", 
            markers=True,
            title="Total Space Budget ($ Billions) by Year (2000-2025)"
        )
        st.plotly_chart(fig_budget, use_container_width=True)

        st.subheader("2. Mission Success Rate vs. Budget")
        fig_scatter = px.scatter(
            filtered_df,
            x="Budget (in Billion $)",
            y="Success Rate (%)",
            color="Mission Type",
            hover_data=["Country", "Mission Name", "Technology Used"],
            title="Budget vs. Success Rate by Mission Type"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        st.subheader("3. Technology Used vs. Average Mission Duration")
        avg_dur_tech = filtered_df.groupby("Technology Used")["Duration (in Days)"].mean().reset_index()
        fig_tech = px.bar(
            avg_dur_tech,
            x="Technology Used",
            y="Duration (in Days)",
            color="Technology Used",
            title="Average Mission Duration (Days) by Technology Used"
        )
        st.plotly_chart(fig_tech, use_container_width=True)

# ---------------------------------------------------------
# Page 6: Correlation Heatmap
# ---------------------------------------------------------
elif menu == "Correlation Heatmap":
    st.title("🔥 Correlation Heatmap")
    
    st.markdown("""
    The correlation matrix evaluates linear relationships between key numerical features:
    `Year`, `Budget (in Billion $)`, `Success Rate (%)`, and `Duration (in Days)`.
    """)

    if filtered_df.empty:
        st.warning("No data available for the current filter settings.")
    else:
        corr_matrix = filtered_df.corr(numeric_only=True)
        
        col1, col2 = st.columns([2, 1])
        with col1:
            fig, ax = plt.subplots(figsize=(7, 5))
            sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".4f", linewidths=0.5, ax=ax)
            ax.set_title("Numerical Features Correlation Matrix", fontsize=14)
            st.pyplot(fig)
            
        with col2:
            st.markdown("##### Correlation Values")
            st.dataframe(corr_matrix, use_container_width=True)

        st.info("""
        **Notebook Insight:** 
        Values close to 0 indicate that Year, Budget, Success Rate, and Duration have little to no linear dependence, behaving largely independently within this dataset.
        """)

# ---------------------------------------------------------
# Page 7: 3D Interactive Plot
# ---------------------------------------------------------
elif menu == "3D Interactive Plot":
    st.title("🎲 3D Interactive Plot")
    st.markdown("Explore interactions across **Budget**, **Success Rate**, and **Duration** in full 3D space with zoom, rotate, and hover capabilities.")

    if filtered_df.empty:
        st.warning("No data available for the current filter settings.")
    else:
        fig_3d = px.scatter_3d(
            filtered_df,
            x="Budget (in Billion $)",
            y="Success Rate (%)",
            z="Duration (in Days)",
            color="Country",
            symbol="Mission Type",
            hover_name="Mission Name",
            hover_data=["Year", "Technology Used", "Satellite Type"],
            title="3D Visualization: Budget vs. Success Rate vs. Duration"
        )
        
        fig_3d.update_layout(
            margin=dict(l=0, r=0, b=0, t=40),
            scene=dict(
                xaxis_title="Budget ($B)",
                yaxis_title="Success Rate (%)",
                zaxis_title="Duration (Days)"
            )
        )
        st.plotly_chart(fig_3d, use_container_width=True)

# ---------------------------------------------------------
# Page 8: Conclusion
# ---------------------------------------------------------
elif menu == "Conclusion":
    st.title("📝 Key Insights & Conclusions")
    
    st.markdown("""
    ### 📌 Main Findings from the Global Space Exploration Analysis:
    
    1. **Balanced Global Participation**:
       - Leading nations (China, USA, India, Japan, France, Russia, Israel, Germany, UAE, etc.) demonstrate steady, active mission launches across the 2000–2025 period.
       
    2. **Budget & Success Independence**:
       - The numerical correlation between mission budget and success rate is close to zero ($-0.001052$). Higher spending does not automatically guarantee a higher success percentage.
       
    3. **Technology Diversity**:
       - Missions are evenly distributed across technologies such as **AI Navigation**, **Nuclear Propulsion**, **Reusable Rockets**, **Solar Propulsion**, and **Traditional Rockets**.
       
    4. **Mission Types & Objectives**:
       - Both Manned and Unmanned missions are represented in balanced ratios. Primary satellite purposes include **Communication**, **Spy/Reconnaissance**, **Weather Monitoring**, **Research**, and **Navigation**.
       
    5. **Environmental Impact**:
       - Space missions exhibit variable environmental impact rankings (Low, Medium, High), underscoring the growing focus on sustainable rocket technologies like Reusable and Solar propulsion.
    """)
    
    st.success("🎉 Dashboard execution complete!")