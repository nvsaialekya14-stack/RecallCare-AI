import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / '.env')


class Config:
    BASE_DIR = BASE_DIR
    SECRET_KEY = os.getenv('FLASK_SECRET_KEY') or os.getenv('DJANGO_SECRET_KEY') or 'dev-recallcare-flask-secret'
    DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() in ('1', 'true', 'yes', 'on')
    PORT = int(os.getenv('PORT', '5000') or 5000)

    db_url = os.getenv('DATABASE_URL', '').strip()
    if not db_url:
        db_url = f"sqlite:///{(BASE_DIR / 'recallcare.db').as_posix()}"
    elif db_url.startswith('sqlite:///') and not db_url.startswith('sqlite:////'):
        rel = db_url[len('sqlite:///'):]
        if not os.path.isabs(rel):
            db_url = f"sqlite:///{(BASE_DIR / rel).as_posix()}"

    SQLALCHEMY_DATABASE_URI = db_url
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {'connect_args': {'timeout': 30}}

    # Uploads
    UPLOAD_FOLDER = str(BASE_DIR / 'media')
    KB_UPLOAD_FOLDER = str(BASE_DIR / 'media' / 'kb_documents')
    MAX_CONTENT_LENGTH = 15 * 1024 * 1024  # 15 MB max request
    MAX_CHAT_UPLOAD_BYTES = 5 * 1024 * 1024
    ALLOWED_CHAT_EXTENSIONS = {'.txt', '.pdf', '.png', '.jpg', '.jpeg', '.csv', '.log', '.json'}
    ALLOWED_KB_EXTENSIONS = {'.pdf', '.docx', '.txt', '.csv'}

    # AI / Gemini / Optional Groq / RAG / Hindsight
    LLM_PROVIDER = os.getenv('LLM_PROVIDER', 'gemini').strip().lower()
    LLM_API_KEY = (
        os.getenv('LLM_API_KEY', '').strip()
        or os.getenv('GEMINI_API_KEY', '').strip()
        or os.getenv('GOOGLE_API_KEY', '').strip()
    )
    LLM_MODEL = os.getenv('LLM_MODEL', 'gemini-3.5-flash-lite').strip()
    GROQ_API_KEY = os.getenv('GROQ_API_KEY', '').strip()
    GROQ_MODEL = os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b').strip()

    EMBEDDING_MODEL_NAME = os.getenv('EMBEDDING_MODEL_NAME', 'paraphrase-multilingual-MiniLM-L12-v2').strip()
    CHROMA_PERSIST_DIR = str(BASE_DIR / os.getenv('CHROMA_PERSIST_DIR', 'chroma_db'))

    HINDSIGHT_BASE_URL = os.getenv('HINDSIGHT_BASE_URL', '').strip()
    HINDSIGHT_INFERENCE_URL = os.getenv('HINDSIGHT_INFERENCE_URL', 'https://inference.hindsight.ai').strip()
    HINDSIGHT_API_KEY = os.getenv('HINDSIGHT_API_KEY', '').strip()

    # Email
    EMAIL_HOST = os.getenv('EMAIL_HOST', '').strip()
    EMAIL_PORT = int(os.getenv('EMAIL_PORT', '587') or 587)
    EMAIL_USE_TLS = os.getenv('EMAIL_USE_TLS', 'True').lower() in ('1', 'true', 'yes')
    EMAIL_HOST_USER = os.getenv('EMAIL_HOST_USER', '').strip()
    EMAIL_HOST_PASSWORD = os.getenv('EMAIL_HOST_PASSWORD', '').strip()
    DEFAULT_FROM_EMAIL = os.getenv('DEFAULT_FROM_EMAIL', 'noreply@recallcare.ai')

    WTF_CSRF_ENABLED = True
