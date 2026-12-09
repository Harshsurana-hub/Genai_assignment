from dotenv import load_dotenv
from langchain_groq import GroqVectorStore
import os
from langchain_core.vectorstores import InMemoryVectorStore



from load import load_pdf

from split import split_text

load_dotenv()

def build_vector_store(documents):

    vector_store = InMemoryVectorStore()


    for doc in documents:
        vector_store.add_texts([doc.page_content], metadatas=[doc.metadata])

    return vector_store


if __name__ == "__main__":
    chunks = split_text(load_pdf("/Users/sauravkumar/Desktop/Coding/GenAi/3Dec_/sample pdf/sample.pdf"))
    vector_store = build_vector_store(chunks)
    print(vector_store)



