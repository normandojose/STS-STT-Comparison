import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", os.urandom(32).hex())

    # Azure Speech Service (Entra ID auth)
    AZURE_SPEECH_REGION = os.getenv("AZURE_SPEECH_REGION", "swedencentral")
    AZURE_SPEECH_RESOURCE_ID = os.getenv("AZURE_SPEECH_RESOURCE_ID", "")
    AZURE_SPEECH_ENDPOINT = os.getenv(
        "AZURE_SPEECH_ENDPOINT",
        f"https://{os.getenv('AZURE_SPEECH_CUSTOM_DOMAIN', 'mayabank-speech')}.cognitiveservices.azure.com/",
    )
    AZURE_SPEECH_CUSTOM_DOMAIN = os.getenv("AZURE_SPEECH_CUSTOM_DOMAIN", "mayabank-speech")

    # Upload settings
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload
    UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
