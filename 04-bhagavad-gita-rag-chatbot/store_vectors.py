# Import Path to build file and folder paths safely
from pathlib import Path
# Import chromadb to create and store our local vector database
import chromadb
# Import SentenceTransformer to convert text chunks into numeric embeddings
from sentence_transformers import SentenceTransformer
# Import RecursiveCharacterTextSplitter to split long text into smaller overlapping chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Get the folder where this script is located
BASE_DIR = Path(__file__).resolve().parent
# Set the path to the cleaned Bhagavad-Gita text file created by clean_pdf.py
TEXT_PATH = BASE_DIR / "cleaned_bhagavad_gita.txt"
# Set the folder path where ChromaDB will save the vector database on disk
CHROMA_DIR = BASE_DIR / "chroma_db"
# Set the name of the ChromaDB collection (like a table in a database)
COLLECTION_NAME = "bhagavad_gita_kb"


# Define the main function that chunks text, creates embeddings, and saves them
def main():
    # Check if the cleaned text file exists before proceeding
    if not TEXT_PATH.exists():
        # Raise a helpful error telling the user to run clean_pdf.py first
        raise FileNotFoundError(
            f"Cleaned text file not found at {TEXT_PATH}. Run `python clean_pdf.py` first."
        )

    # Print a status message before reading the text file
    print("Loading cleaned Bhagavad-Gita text...")
    # Open the cleaned text file in read mode with UTF-8 encoding
    with open(TEXT_PATH, "r", encoding="utf-8") as file:
        # Read the entire text file into a single string variable
        text = file.read()

    # Print a status message before splitting the text into chunks
    print("Splitting text into chunks...")
    # Create a text splitter that aims for 600-character chunks with 80 characters of overlap
    splitter = RecursiveCharacterTextSplitter(
        # Maximum number of characters in each chunk
        chunk_size=600,
        # Number of overlapping characters between consecutive chunks so context is not lost
        chunk_overlap=80,
        # Preferred split boundaries in order: paragraphs, lines, sentences, spaces, characters
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    # Split the full text into a list of smaller text chunks
    chunks = splitter.split_text(text)
    # Print how many chunks were created
    print(f"Total chunks created: {len(chunks)}")

    # Print a status message before loading the embedding model
    print("Loading embedding model (all-MiniLM-L6-v2)...")
    # Load the lightweight sentence-transformer model used to create 384-dim vectors
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Print a status message before converting chunks into vectors
    print("Generating embeddings...")
    # Encode every chunk into a vector and convert the result to a plain Python list
    embeddings = model.encode(chunks, show_progress_bar=True).tolist()

    # Print a status message before initializing ChromaDB
    print("Initialising ChromaDB...")
    # Create a persistent ChromaDB client that saves data inside CHROMA_DIR
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Get the existing collection or create a new one using cosine similarity
    collection = client.get_or_create_collection(
        # Name of the collection in ChromaDB
        name=COLLECTION_NAME,
        # Use cosine distance for measuring similarity between vectors
        metadata={"hnsw:space": "cosine"}
    )

    # Generate unique string IDs ("chunk_0", "chunk_1", ...) for every chunk
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    # Create metadata dictionaries for each chunk so we know its index and source file
    metadatas = [
        {
            # Store the chunk's position index
            "chunk_index": i,
            # Store the original PDF filename
            "source": "bhagavad-gita-in-english-source-file.pdf"
        }
        # Repeat for every chunk index
        for i in range(len(chunks))
    ]

    # Insert or update all chunks, embeddings, and metadata in ChromaDB
    collection.upsert(
        # Unique IDs for each vector
        ids=ids,
        # Original text chunks
        documents=chunks,
        # Numeric embedding vectors
        embeddings=embeddings,
        # Metadata for each chunk
        metadatas=metadatas
    )

    # Print confirmation that the vector store is ready
    print("\nVector store ready!")
    # Print the total number of vectors currently saved in the collection
    print(f"Total vectors stored : {collection.count()}")
    # Print the folder path of the ChromaDB database
    print(f"Database location    : {CHROMA_DIR}")
    # Print instructions for the next step
    print("\nNext step: add your GEMINI_API_KEY in .env and run `python chatbot.py` or `python app.py`.")


# Run main() only when this script is executed directly
if __name__ == "__main__":
    # Start building the vector store
    main()
