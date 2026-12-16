import streamlit as st
import streamlit.components.v1 as components


def tracking_panel(height=650):

    components.iframe(
        "http://127.0.0.1:8000/",
        height=height,
        scrolling=False
    )

    st.link_button(
        "Open Full Screen Satellite Tracker",
        "http://127.0.0.1:8000/"
    )

    st.caption(
        "Satellite positions are estimated using "
        "published orbital data and SGP4."
    )