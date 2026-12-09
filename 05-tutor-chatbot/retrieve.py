from load import load_pdf
from split import split_text
from embed import build_vector_store

def ask(store,question , k=3):
    docs = store.similarity_search(question, k=k)
    context = ""
    for r in docs:
        context += r.page_content + "\n"
    return context

if __name__ == "__main__":
    store = build_vector_store(split_text(load_pdf("/Users/sauravkumar/Desktop/Coding/GenAi/3Dec_/sample pdf/sample.pdf")))
question = input("question:")
print(ask(store,question))



