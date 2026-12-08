import os
from dotenv import load_dotenv
from langfuse import get_client

load_dotenv()

langfuse = get_client()

print("Checking Langfuse connection...")

try:
    langfuse.auth_check()
    print("Langfuse connection successful!")

    with langfuse.start_as_current_observation(
        as_type="span",
        name="rag-evaluation-test"
    ) as span:
        span.update(
            input="Testing Langfuse",
            output="Langfuse is working!"
        )

    langfuse.flush()

    print("Test trace sent successfully!")

except Exception as e:
    print("Error:", str(e))