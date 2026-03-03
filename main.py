import streamlit as st

st.set_page_config(page_title="Készletszimuláció", layout="wide")

st.title("📦 Készletszimuláció")
st.markdown("""
Válassz modult a bal oldali menüből:

- **📋 Vevői rendelés** – SALESQTY + CREATEDDATETIME alapú elemzés
- **🏭 Félkésztermék fogyás** – QTY + DATE alapú gyártási elemzés
""")
