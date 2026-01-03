import os
from dotenv import load_dotenv
from crewai import LLM
import logging

## configure Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

## load environment variables
load_dotenv()
gemini_api_key = os.getenv("GOOGLE_API_KEY")


def get_llm():
    try:
        return LLM(model="gemini/gemini-2.0-flash", 
                            verbose= True,
                            temperature =0.1,
                            google_api_key = gemini_api_key)
    except Exception as e:
        logger.error(f"Error initiating LLM : {str(e)}")
        raise Exception(f"Failed to initialize AI Model : {str(e)}")

def test_llm():
    llm = get_llm()
    try:
        # Simple prompt to check everything works
        response = llm.call("Who invented electric bulb?")
        #response = llm("Say hello in one short sentence.")
        print("LLM response:", response)
    except Exception as e:
        print("Error when calling LLM:", e)

if __name__ == "__main__":
    test_llm()
