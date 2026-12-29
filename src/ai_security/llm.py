"""Every model the project calls, all through OpenRouter."""
import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from .paths import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

MODEL = "deepseek/deepseek-v4.1-flash"
EMBEDDING_MODEL = "openai/text-embedding-3-small"  # DeepSeek has no embedding model
BASE_URL = "https://openrouter.ai/api/v1"
KEY_NAME = "OPENROUTER_PILOT_KEY"
NO_REASONING = {"reasoning": {"enabled": False}}


def chat_model(**options):
    return ChatOpenAI(model=MODEL, base_url=BASE_URL, api_key=os.environ[KEY_NAME], extra_body=NO_REASONING, **options)


def embedding_model():
    # The index was built with this same model, so it does not need rebuilding.
    # check_embedding_ctx_length=False sends text, not OpenAI token ids.
    return OpenAIEmbeddings(model=EMBEDDING_MODEL, base_url=BASE_URL, api_key=os.environ[KEY_NAME],
                            check_embedding_ctx_length=False)
