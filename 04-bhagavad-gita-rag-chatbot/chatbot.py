# Import os to read environment variables like GEMINI_API_KEY
import os
# Import Path to build file paths relative to this script
from pathlib import Path
# Import chromadb to query our saved vector database
import chromadb
# Import SentenceTransformer to embed the user's question
from sentence_transformers import SentenceTransformer
# Import Google's Gemini SDK to generate answers from retrieved context
import google.generativeai as genai
# Import load_dotenv to load variables from the .env file
from dotenv import load_dotenv

# Get the folder where this script is located
BASE_DIR = Path(__file__).resolve().parent
# Set the folder path where ChromaDB is stored
CHROMA_DIR = BASE_DIR / "chroma_db"
# Set the name of the ChromaDB collection to query
COLLECTION_NAME = "bhagavad_gita_kb"

# Load environment variables from Project-04/.env
load_dotenv(BASE_DIR / ".env")
# Read the GEMINI_API_KEY value and strip any extra whitespace
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# Check if the API key is missing or still set to the placeholder text
if not API_KEY or API_KEY == "your_gemini_api_key_here":
    # Stop the program and tell the user where to put their API key
    raise EnvironmentError(
        "GEMINI_API_KEY not set.\n"
        "Open Project-04/.env and replace 'your_gemini_api_key_here' with your actual Gemini API key."
    )

# Configure the Gemini SDK with our API key
genai.configure(api_key=API_KEY)
# Read the model name from .env, defaulting to gemini-2.5-flash
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Print startup banner message
print("GitaGuide AI starting up...")
# Print status before loading the embedding model
print("Loading embedding model...")
# Load the same embedding model that was used to create the vector store
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Print status before connecting to ChromaDB
print("Connecting to vector store...")
# Try connecting to the persistent ChromaDB folder
try:
    # Open the persistent ChromaDB client
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Get the Bhagavad-Gita collection
    collection = client.get_collection(name=COLLECTION_NAME)
    # Print how many vectors were loaded
    print(f"Vector store ready ({collection.count()} vectors loaded)")
# Handle the case where the vector store has not been created yet
except Exception:
    # Tell the user to run store_vectors.py first
    print("Vector store not found! Please run: python store_vectors.py first.")
    # Exit the program with a non-zero error code
    raise SystemExit(1)

# Initialize the Gemini generative model
llm = genai.GenerativeModel(MODEL_NAME)


def rag_query(user_question: str, top_k: int = 4) -> str:
    query_embedding = embed_model.encode([user_question]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
        include=["documents", "distances"]
    )

    # Extract the list of retrieved text chunks for the first (only) query
    retrieved_chunks = results["documents"][0]
    # Extract the corresponding cosine distance scores
    distances = results["distances"][0]

    # Format the retrieved chunks with their relevance scores into one context string
    context_block = "\n\n---\n\n".join(
        # Compute similarity score as (1 - distance) and label each chunk
        f"[Source chunk {i + 1} | relevance: {1 - dist:.2f}]\n{chunk}"
        # Loop over each chunk and distance pair
        for i, (chunk, dist) in enumerate(zip(retrieved_chunks, distances))
    )

    # Build the final prompt instructing Gemini to answer strictly from the retrieved context
    prompt = f"""You are GitaGuide AI, a helpful and respectful assistant that answers questions based on the Bhagavad-Gita (English translation by Ramananda Prasad, Ph.D.).

Use ONLY the RETRIEVED CONTEXT below as your primary source. Cite verse numbers (e.g., 2.47, 18.66) when they appear in the context.
If the context does not contain the answer, clearly say that the provided text does not cover that topic instead of making things up.

RETRIEVED CONTEXT:
{context_block}

USER QUESTION:
{user_question}

ANSWER:"""

    # Send the augmented prompt to Gemini and get the response
    response = llm.generate_content(prompt)
    # Return the generated text from Gemini
    return response.text


# Define the interactive terminal chat loop
def chat():
    # Print a top divider line
    print("\n" + "=" * 60)
    # Print the chatbot title
    print("  GitaGuide AI — Bhagavad-Gita RAG Chatbot")
    # Print a bottom divider line
    print("=" * 60)
    # Print usage instructions
    print("  Ask any question about the Bhagavad-Gita.")
    # Print exit instructions
    print("  Type 'quit' or 'exit' to leave.\n")

    # Keep asking for user input until the user decides to quit
    while True:
        # Use try/except to handle Ctrl+C or unexpected API errors gracefully
        try:
            # Print a separator line before each question
            print("-" * 60)
            # Read the user's question from the terminal and trim whitespace
            user_input = input("You: ").strip()

            # Check if the user pressed Enter without typing anything
            if not user_input:
                # Ask the user to type a question and restart the loop
                print("Please enter a question.")
                continue

            # Check if the user typed an exit command
            if user_input.lower() in {"quit", "exit", "bye", "q"}:
                # Print a goodbye message and break out of the loop
                print("\nGitaGuide AI: Peace be with you. Goodbye!\n")
                break

            # Let the user know the RAG pipeline is running
            print("\nSearching Bhagavad-Gita & generating answer...\n")
            # Call rag_query() to retrieve context and generate an answer
            answer = rag_query(user_input)
            # Print the chatbot's answer
            print(f"GitaGuide AI:\n{answer}\n")

        # Handle Ctrl+C cleanly without showing a traceback
        except KeyboardInterrupt:
            # Print a goodbye message and exit the loop
            print("\n\nGitaGuide AI: Peace be with you. Goodbye!\n")
            break
        # Catch any other runtime or API errors and print them
        except Exception as e:
            # Display the error message and keep the chat running
            print(f"\nError: {e}\n")


# Run chat() only when this script is executed directly
if __name__ == "__main__":
    # Start the terminal chat loop
    chat()
