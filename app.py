import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from pypdf import PdfReader

load_dotenv()

st.title("🎯 Placement Prep Agent")
st.caption("Your resume is sent to Google's Gemini model. Remove phone and address before uploading.")
if "memory" not in st.session_state:
    st.session_state.memory = InMemorySaver()
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.chat = []

resume_file = st.sidebar.file_uploader("Upload your resume (PDF)", type="pdf")
job_text = st.sidebar.text_area("Paste the job description", height=250)

if not resume_file or not job_text:
    st.info("Add your resume and a job description on the left to begin.")
    st.stop()

resume_text = "\n".join(p.extract_text() or "" for p in PdfReader(resume_file).pages)

def read_resume() -> str:
    """Read the student's resume."""
    return resume_text

def read_job_description() -> str:
    """Read the job description the student is targeting."""
    return job_text

agent = create_agent(
    model="google_genai:gemini-3.5-flash-lite",
    tools=[read_resume, read_job_description],
    system_prompt=(
        "You are a placement coach. Use your tools to read the resume and "
        "job description. Never invent skills. In a mock interview, ask one "
        "question at a time, then give short honest feedback on the answer."
    ),
    checkpointer=st.session_state.memory,
)

for role, text in st.session_state.chat:
    st.chat_message(role).write(text)

question = st.chat_input("Ask about skill gaps or start a mock interview")

if question:
    st.chat_message("user").write(question)
    try:
        with st.spinner("Thinking..."):
            result = agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                {"configurable": {"thread_id": st.session_state.thread_id}},
            )
        answer = result["messages"][-1].text
        st.chat_message("assistant").write(answer)
        st.session_state.chat += [("user", question), ("assistant", answer)]
    except Exception:
        st.error("The AI model didn't respond. Please try again in a minute.")
