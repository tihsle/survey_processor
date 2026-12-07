import os
import re
import json
import spacy
from anthropic import Anthropic

# Load local NLP model
nlp = spacy.load("en_core_web_sm")
client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """
You are a support quality analyst triaging post-ticket customer service surveys.
Analyze the scrubbed survey comment and return ONLY a valid JSON object with no markdown formatting:
{
  "sentiment": "positive" | "neutral" | "negative",
  "main_topic": "short 2-4 word category (e.g., Response Time, Billing Error, Agent Knowledge, Technical Resolution)",
  "attention_needed": true | false,
  "reason": "1 concise sentence explaining why attention is or is not needed"
}

Rules for attention_needed:
- Set to true if sentiment is negative, the issue remains unresolved, the customer threatens churn/escalation, or a policy/billing failure is mentioned.
- Set to false for routine praise, neutral feedback, or resolved minor issues.
"""

def scrub_pii(text: str, known_names: list[str] = None) -> str:
    """Strips names, emails, phones, and ticket/account IDs locally before API transmission."""
    # 1. Deterministic replacement for known ticket metadata (customer/agent names)
    if known_names:
        for name in known_names:
            if name:
                text = re.sub(re.escape(name), "[PERSON]", text, flags=re.IGNORECASE)

    # 2. Regex for emails, phone numbers, and internal ticket/account IDs
    text = re.sub(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b', '[EMAIL]', text)
    text = re.sub(r'\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b', '[PHONE]', text)
    text = re.sub(r'\b(?:TKT|ACCT|INC|#)-?\d{4,10}\b', '[ID]', text, flags=re.IGNORECASE)

    # 3. Local NER for remaining person names
    doc = nlp(text)
    for ent in sorted(doc.ents, key=lambda e: e.start_char, reverse=True):
        if ent.label_ == "PERSON":
            text = text[:ent.start_char] + "[PERSON]" + text[ent.end_char:]
    return text

def process_survey(raw_text: str, known_names: list[str] = None) -> dict:
    scrubbed_text = scrub_pii(raw_text, known_names)
    
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
      #  temperature=0.0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Survey comment: {scrubbed_text}"}]
    )
    
    raw_reply = response.content[0].text.strip()
    # Strip markdown code fences if Claude includes them
    clean_json = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_reply).strip()
    result = json.loads(clean_json)

    #result = json.loads(response.content[0].text.strip())
    result["scrubbed_input"] = scrubbed_text
    return result

if __name__ == "__main__":
    sample_surveys = [
        {"text": "Sarah Jenkins fixed my login issue on ticket #88412 in ten minutes. Super helpful!", "names": ["Sarah Jenkins"]},
        {"text": "Still broken!! Nobody called me back at 555-019-8372 or john.doe@example.com. Canceling my service.", "names": ["John Doe"]},
        {"text": "Ticket TKT-99201 took three days to close, which was slow, though the final fix worked.", "names": []}
    ]

    for idx, item in enumerate(sample_surveys, 1):
        output = process_survey(item["text"], item["names"])
        print(f"Survey {idx} Output:\n{json.dumps(output, indent=2)}\n")