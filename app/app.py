from pipeline.pipeline import AnimeRecommendationPipeline
import streamlit as st
import os
import sys
from dotenv import load_dotenv

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

load_dotenv(override=True)


@st.cache_resource
def init_pipeline():
    return AnimeRecommendationPipeline()


pipeline = init_pipeline()

st.title("Anime Recommender System")

query = st.text_input("Enter your Anime preference eg.: Light hearted anime with School settings")
if query:
    with st.spinner("Fetching recommendataion for you.."):
        response = pipeline.recommend(query)
        st.markdown("### Recommendation")

        st.write(response)
