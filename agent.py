from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from pypdf import PdfReader

load_dotenv()

def read_resume() -> str:
    """Read the student's resume."""
    try:
        reader = PdfReader("resume.pdf")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except FileNotFoundError:
        return "ERROR: resume.pdf is missing. Ask the user to add it."

def read_job_description() -> str:
    """Read the job description the student is targeting."""
    try:
        with open("jd.txt", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except FileNotFoundError:
        return "ERROR: jd.txt is missing. Ask the user to add it."

agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[read_resume, read_job_description],
    system_prompt=(
        "You are a placement coach. Use your tools to read the resume and "
        "job description. Never invent skills. In a mock interview, ask one "
        "question at a time, then give short honest feedback on the answer."
    ),
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "interview-1"}}

print("Type 'exit' to stop.")
while True:
    question = input("\nYou: ")
    if question.lower() == "exit":
        break
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": question}]}, config
        )
        print("Coach:", result["messages"][-1].text)
    except Exception as error:
        print("Something went wrong, please try again:", error)