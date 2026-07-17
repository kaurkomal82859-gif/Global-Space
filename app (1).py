import numpy as np
import pandas as pd
import matplotlib as mpl
import seaborn as sns 
import plotly.express as px
import streamlit as st 

st.set_page_config(page_title="Global Space Exploration Analysis", page_icon="rocket", Layout="wide")
st.title("Global Space Exploration Analysis")

st.sidebar.title("Navigation")
menu = st.sidebar.radio("Select option", ["home", "Dataset Preview", "Data Information", "Statistical analysis", "Data Clearning"])

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
else:
    df = None
