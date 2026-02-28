"""
test_generator.py
------------------
Uses Azure OpenAI (GPT-4) to automatically generate test cases
from plain-English requirements or user stories.

Author: Neeraj Yadav
"""

import os
import json
from openai import AzureOpenAI
from dotenv import load_dotenv

load_dotenv("../azure-ai/.env")

# Azure OpenAI Configuration
client = AzureOpenAI(
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-01"
)
DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4")

SYSTEM_PROMPT = """
You are an expert QA Automation Engineer with 10+ years of experience.
Your task is to generate comprehensive test cases from requirements.

For each requirement, generate test cases in the following JSON format:
{
  "test_cases": [
    {
      "test_id": "TC001",
      "test_name": "descriptive_test_name",
      "category": "positive|negative|edge_case|performance",
      "priority": "high|medium|low",
      "preconditions": ["list of preconditions"],
      "test_steps": ["step 1", "step 2", "..."],
      "expected_result": "clear expected outcome",
      "automation_feasibility": "easy|medium|complex"
    }
  ]
}

Always generate:
- At least 2 positive test cases
- At least 2 negative test cases  
- At least 1 edge case
Return ONLY valid JSON, no extra text.
"""


def generate_test_cases(requirement: str, num_cases: int = 5) -> dict:
    """
    Generate test cases from a requirement using Azure OpenAI.

    Args:
        requirement: Plain-English requirement or user story
        num_cases: Number of test cases to generate

    Returns:
        Dictionary containing generated test cases
    """
    print(f"🧠 Generating {num_cases} test cases using Azure OpenAI...")
    print(f"📋 Requirement: {requirement[:80]}...\n")

    user_prompt = f"""
Generate {num_cases} comprehensive test cases for the following requirement:

REQUIREMENT:
{requirement}

Focus on: functional testing, boundary conditions, and error handling.
Return valid JSON only.
"""

    response = client.chat.completions.create(
        model=DEPLOYMENT_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.7,
        max_tokens=2000
    )

    content = response.choices[0].message.content.strip()

    # Parse JSON response
    test_cases = json.loads(content)
    return test_cases


def format_test_cases_for_display(test_cases: dict):
    """Print generated test cases in readable format."""
    cases = test_cases.get("test_cases", [])
    print(f"✅ Generated {len(cases)} test cases:\n")
    print("=" * 60)

    for tc in cases:
        print(f"\n🧪 {tc['test_id']}: {tc['test_name']}")
        print(f"   Category  : {tc['category'].upper()}")
        print(f"   Priority  : {tc['priority'].upper()}")
        print(f"   Automation: {tc['automation_feasibility']}")
        print(f"   Steps     :")
        for i, step in enumerate(tc['test_steps'], 1):
            print(f"     {i}. {step}")
        print(f"   Expected  : {tc['expected_result']}")

    print("\n" + "=" * 60)


def save_test_cases(test_cases: dict, output_path: str = "../reports/generated_test_cases.json"):
    """Save generated test cases to JSON file."""
    with open(output_path, "w") as f:
        json.dump(test_cases, f, indent=2)
    print(f"\n💾 Test cases saved to {output_path}")


# ─────────────────────────────────────────────
# Sample Usage
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🤖 AI Test Intelligence — Test Case Generator")
    print("-" * 50)

    # Example requirement
    sample_requirement = """
    As a registered user, I want to be able to reset my password via email
    so that I can regain access to my account if I forget my password.
    
    Acceptance Criteria:
    - User enters registered email address
    - System sends reset link within 2 minutes
    - Reset link expires after 24 hours
    - New password must be at least 8 characters with 1 uppercase and 1 number
    - User cannot reuse last 3 passwords
    """

    test_cases = generate_test_cases(sample_requirement, num_cases=6)
    format_test_cases_for_display(test_cases)
    save_test_cases(test_cases)
