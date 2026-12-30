# Placement Prep Agent
An AI agent that compares your resume with a job description,
finds skill gaps and runs a mock interview.

**Live demo:** https://placement-prep-agent-cappv9uvfvhwjekue5v45pb.streamlit.app/

## Features
- Reads your resume and the job description using tools
- Finds missing skills
- Runs a mock interview and remembers the conversation

## Tech stack
Python, LangChain, LangGraph, Gemini API, Streamlit

## Run locally
1. pip install -r requirements.txt
2. Add GOOGLE_API_KEY to a .env file
3. streamlit run app.py
