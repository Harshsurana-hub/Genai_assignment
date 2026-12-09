import os 
import dotenv
from langchain_groq import GroqVectorStore
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf     
from split import split_text
from dotenv import load_dotenv
from embed import build_vector_store

load_dotenv()

llm = chatOllama(model="qwen2.5:1.5b")

def ask(question , context):
    prompt = (f"Question: {question}\nContext: {context}" )
    answer = llm.invoke(prompt)
    return answer.content


if __name__ == "__main__":
    store = build_vector_store(split_text(load_pdf("/Users/sauravkumar/Desktop/Coding/GenAi/3Dec_/sample pdf/sample.pdf")))
    question = input("question:")
    docs = store.similarity_search(question, k=3)
    context = ""
    for r in docs:
        context += r.page_content + "\n"
    print(ask(question,context))
while True:
    question = input("question:")
    docs = store.similarity_search(question, k=3)
    context = ""
    for r in docs:
        context += r.page_content + "\n"
    print(ask(question,context))