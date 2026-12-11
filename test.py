import os
from dotenv import load_dotenv

# Load variables from the .env file into the system environment
load_dotenv()

# Check if the environment variable was loaded correctly
if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError(
        "GOOGLE_API_KEY not found. Please add it to your .env file."
    )

print("Gemini API key loaded successfully.")