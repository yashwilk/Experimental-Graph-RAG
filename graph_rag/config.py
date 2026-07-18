import os

import nltk
from dotenv import load_dotenv


def setup_environment():
    # Loads .env, sets required environment variables, and fetches required nltk corpora.
    load_dotenv()
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    nltk.download("punkt", quiet=True)
    nltk.download("wordnet", quiet=True)
