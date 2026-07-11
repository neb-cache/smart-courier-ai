import streamlit as st

from modules.presentation_deck import render_presentation_deck


st.set_page_config(page_title="Smart Courier AI Presentation", layout="wide")
render_presentation_deck()
