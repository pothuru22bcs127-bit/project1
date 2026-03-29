import streamlit as st
from utils import retrieve
from openai import OpenAI
import speech_recognition as sr

client = OpenAI(api_key=AIzaSyChDILDbDHKMFstBgwIBnu3lJ9n_t_IP_k)

st.title(" GAT Q&A Chatbot")

# Chat history
if "history" not in st.session_state:
    st.session_state.history = ""

# Input
query = st.text_input("Ask your question")

# Voice input
if st.button(" Speak"):
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Listening...")
        audio = r.listen(source)
    try:
        query = r.recognize_google(audio)
        st.success(f"You said: {query}")
    except:
        st.error("Could not understand")

# Search depth
top_k = st.slider("Search Depth", 1, 5, 3)

# Submit
if st.button("Submit") and query:
    context_list = retrieve(query, top_k)
    context = "\n".join(context_list)

    answer = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "user",
            "content": f"""
Answer using only this context:

{context}

Question: {query}
"""
        }]
    )

    result = answer.choices[0].message.content

    # Save history
    st.session_state.history += f"\nUser: {query}\nBot: {result}"

    # Output
    st.write(" Answer")
    st.write(result)

    st.write(" Context Used")
    st.write(context)]
