from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_text(documents):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)
    return chunks

if __name__ == "__main__":
    chunks = split_text(load_pdf())
    print(len(chunks))
    print(chunks)
