from langchain_openai import ChatOpenAI
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

def get_response(question):
    llm = ChatOpenAI(temperature=0.5)
    response = llm.invoke(question)
    return response.content

st.set_page_config(page_title="Q&A")

st.header("Langchain Application")

input = st.text_input("Input: ", key="input")
response = get_response(input)

submit = st.button("Ask the question")

if submit:
    st.subheader("The response is...")
    st.write(response)