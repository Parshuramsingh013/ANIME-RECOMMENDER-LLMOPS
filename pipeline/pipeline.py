from src.vector_store import VectoreStoreBuilder
from src.recommender import AnimeRecommender
from utils.logger import get_logger
from utils.custom_exception import CustomException
import os
from dotenv import load_dotenv

load_dotenv(override=True)

GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
MODEL_NAME = (os.getenv("MODEL_NAME") or "").strip()

if not GROQ_API_KEY or not MODEL_NAME:
    raise RuntimeError("GROQ_API_KEY and MODEL_NAME must be configured in the environment.")
# print(GROQ_API_KEY, MODEL_NAME)

logger = get_logger(__name__)


class AnimeRecommendationPipeline:
    def __init__(self, persist_dir="chroma_db"):
        try:
            logger.info("Initializing Recommendation Pipeline")

            vector_builder = VectoreStoreBuilder(csv_path="data/anime_with_synopsis.csv", persist_dir=persist_dir)

            retriever = vector_builder.load_vector_store()

            # Debug retriever interface
            logger.info(f"Retriever methods: {dir(retriever)}")

            self.recommender = AnimeRecommender(retriever=retriever, api_key=GROQ_API_KEY, model_name=MODEL_NAME)

            logger.info("Pipeline Initialized successfully...")

        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {str(e)}")
            raise CustomException("Error during pipeline initialization", e)

    def recommend(self, query: str) -> str:
        try:
            logger.info(f"Received a query: {query}")

            recommendation = self.recommender.get_recommendation(query)

            logger.info("Recommendation generated successfully...")
            return recommendation

        except Exception as e:
            logger.error(f"Failed to get recommendation: {str(e)}")
            raise CustomException("Error during getting recommendation", e)
