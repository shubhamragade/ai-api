import os
from dotenv import load_dotenv
from services.llm_service import LLMService
from services.intent_service import detect_intent, Intent

load_dotenv()

def test_intent_detection():
    print("Initializing LLMService...")
    llm = LLMService()

    tests = [
        ("I need to log a bug for the login page", Intent.CREATE_TICKET),
        ("Generate a company overview report", Intent.GENERATE_REPORT),
        ("What is your phone number?", Intent.CONTACT_INFO),
        ("Who founded Fluid AI?", Intent.GENERAL_QA),
        ("I have an issue with my screen", Intent.CREATE_TICKET),
        ("Where is Fluid AI located?", Intent.CONTACT_INFO)
    ]

    for q, expected in tests:
        print(f"\nTesting: '{q}'")
        result = detect_intent(q, llm)
        print(f"Result:   {result}")
        print(f"Expected: {expected}")
        if result == expected:
            print("✅ PASS")
        else:
            print("❌ FAIL")

if __name__ == "__main__":
    test_intent_detection()
