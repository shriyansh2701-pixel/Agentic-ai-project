import os
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool

# =============================================================================
# 1. CONFIGURATION (Google Gemini)
# =============================================================================

# 🔴 IMPORTANT: You MUST paste your real Google API Key here.
# The code will fail if you leave it as "AIzaSy..."
os.environ["GOOGLE_API_KEY"] = "AIzaSyDrd8fXpCaqCgzWUaMX7INBXl2OZuhnTlg" 

# We use CrewAI's native 'LLM' class.
# notice the "gemini/" prefix? That fixes your 404 error.
my_llm = LLM(
    model="gemini/gemini-2.5-flash",
    verbose=True,
    temperature=0.5,
    api_key=os.environ["GOOGLE_API_KEY"]
)

# =============================================================================
# 2. THE TOOL
# =============================================================================

class BankPolicyTool(BaseTool):
    name: str = "Search Bank Policy"
    description: str = "Useful to find bank rules. Input should be a search term like 'fraud' or 'refund'."

    def _run(self, query: str) -> str:
        # Mock Database Logic
        policies = {
            "fraud": "POLICY 9.1: Unauthorized Transaction. If reported within 24 hours, the customer has 0 liability. Immediate card freeze required.",
            "refund": "POLICY 4.2: Refunds under $50 can be auto-credited. Refunds over $50 require Manager Approval (Tier 2).",
            "fee": "POLICY 2.1: Overdraft fees are $35. Waivable once per 12-month period for customers with >3 years tenure."
        }
        for key, text in policies.items():
            if key in query.lower():
                return text
        return "Policy not found. Refer to General Terms of Service."

search_tool = BankPolicyTool()

# =============================================================================
# 3. DEFINE THE AGENTS
# =============================================================================

triage_agent = Agent(
    role='Senior Triage Officer',
    goal='Classify email urgency and intent accurately.',
    backstory='You are a veteran bank manager. You can spot fraud or angry customers instantly.',
    llm=my_llm,
    verbose=True
)

analyst_agent = Agent(
    role='Financial Data Analyst',
    goal='Extract structured entities (Dates, Money, IDs) from text.',
    backstory='You are a meticulous data extractor. You only extract facts.',
    llm=my_llm,
    verbose=True
)

writer_agent = Agent(
    role='Customer Success Lead',
    goal='Draft a compliant, empathetic, and actionable response.',
    backstory='You write the final emails. You must consult the Policy Tool to ensure your promises are legal.',
    llm=my_llm,
    verbose=True,
    tools=[search_tool] 
)

# =============================================================================
# 4. DEFINE THE TASKS
# =============================================================================

incoming_email = """
SUBJECT: URGENT HELP NEEDED
From: john.doe@example.com

I just got a notification for a charge of $500.00 at 'TechGadget Store' 
dated yesterday (Dec 12th). I did NOT make this purchase! 
I still have my card (ending in 4421) with me. 
Please stop this, I can't afford to lose this money!
"""

task_classify = Task(
    description=f"Analyze this email: '{incoming_email}'. Return the Intent and Urgency.",
    expected_output="A summary of urgency and intent.",
    agent=triage_agent
)

task_extract = Task(
    description=f"Extract Merchant Name, Amount, Date, and Card Number from: '{incoming_email}'.",
    expected_output="A list of extracted entities.",
    agent=analyst_agent
)

task_draft = Task(
    description=(
        "Draft a response. Use the Urgency from Triage and Data from Analyst. "
        "You MUST use the 'Search Bank Policy' tool to find the 'fraud' rule. "
        "If the policy says freeze, say we froze the card."
    ),
    expected_output="A final email draft.",
    agent=writer_agent
)

# =============================================================================
# 5. EXECUTION
# =============================================================================

finance_crew = Crew(
    agents=[triage_agent, analyst_agent, writer_agent],
    tasks=[task_classify, task_extract, task_draft],
    process=Process.sequential,
    verbose=True
)

print("\n\n################ STARTING AGENT ################\n")
result = finance_crew.kickoff()

print("\n\n################ FINAL DRAFT ################\n")
print(result)