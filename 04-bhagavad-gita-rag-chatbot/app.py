# Import os to read environment variables
import os
# Import Path to build file paths cleanly
from pathlib import Path
# Import chromadb to connect to our local vector database
import chromadb
# Import Flask helpers to serve HTML pages and JSON API responses
from flask import Flask, request, jsonify, render_template
# Import SentenceTransformer to embed incoming user questions
from sentence_transformers import SentenceTransformer
# Import Google's Gemini SDK to generate answers
import google.generativeai as genai
# Import load_dotenv to load secrets from the .env file
from dotenv import load_dotenv

# Get the directory where this app.py file lives
BASE_DIR = Path(__file__).resolve().parent
# Set the path to the ChromaDB folder
CHROMA_DIR = BASE_DIR / "chroma_db"
# Set the name of the ChromaDB collection
COLLECTION_NAME = "bhagavad_gita_kb"

# Load environment variables from Project-04/.env
load_dotenv(BASE_DIR / ".env")
# Read GEMINI_API_KEY from environment and strip any whitespace
API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
# Read the Gemini model name from .env, defaulting to gemini-2.5-flash
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# Create the Flask web application instance
app = Flask(__name__)

# Print server startup message
print("GitaGuide AI Web Server starting...")
# Print status before loading the embedding model
print("Loading embedding model (all-MiniLM-L6-v2)...")
# Load the sentence-transformer model for query embeddings
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Print status before connecting to ChromaDB
print("Connecting to ChromaDB vector store...")
# Try opening the ChromaDB collection
try:
    # Create a persistent ChromaDB client pointing to CHROMA_DIR
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Load the Bhagavad-Gita vector collection
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    # Print the number of vectors available in the store
    print(f"Vector store ready ({collection.count()} vectors)")
# Handle the case where store_vectors.py hasn't been run yet
except Exception as e:
    # Print a warning so the developer knows to run store_vectors.py
    print(f"Vector store not found! Run: python store_vectors.py first. ({e})")
    # Set collection to None so /health and /ask can report the status safely
    collection = None

# Check if a real Gemini API key was provided in .env
if API_KEY and API_KEY != "your_gemini_api_key_here":
    # Configure the Gemini SDK with the API key
    genai.configure(api_key=API_KEY)
    # Create the Gemini generative model instance
    llm = genai.GenerativeModel(MODEL_NAME)
    # Confirm that the LLM is ready
    print(f"Gemini LLM ready ({MODEL_NAME})")
# Handle missing or placeholder API key without crashing the web server
else:
    # Set llm to None so /ask can return a helpful reminder
    llm = None
    # Print a warning in the server console
    print("WARNING: GEMINI_API_KEY is not set in .env yet.")


# Define the RAG pipeline function that returns an answer and source snippets
def rag_query(user_question: str, top_k: int = 4) -> dict:
    # Check if the vector store is available
    if not collection:
        # Return a friendly message if ChromaDB is not initialized yet
        return {
            "answer": "Vector store not initialised. Please run `python store_vectors.py` first.",
            "sources": []
        }

    # Check if the Gemini model is configured
    if not llm:
        # Return a friendly message reminding the user to set GEMINI_API_KEY
        return {
            "answer": "GEMINI_API_KEY is not set yet. Add your key to Project-04/.env and restart the server.",
            "sources": []
        }

    # Step 1: Convert the user's question into an embedding vector
    query_embedding = embed_model.encode([user_question]).tolist()

    # Step 2: Search ChromaDB for the top_k most relevant chunks
    results = collection.query(
        # Pass the question vector
        query_embeddings=query_embedding,
        # Number of chunks to retrieve
        n_results=top_k,
        # Ask ChromaDB to return the text documents and cosine distances
        include=["documents", "distances"]
    )

    # Extract the retrieved text chunks for the query
    retrieved_chunks = results["documents"][0]
    # Extract the cosine distance for each retrieved chunk
    distances = results["distances"][0]

    # Step 3: Format all retrieved chunks into a single context block
    context_block = "\n\n---\n\n".join(
        # Show chunk number and relevance percentage (1 - cosine_distance)
        f"[Chunk {i + 1} | relevance: {1 - dist:.0%}]\n{chunk}"
        # Iterate through each chunk and its distance
        for i, (chunk, dist) in enumerate(zip(retrieved_chunks, distances))
    )

    # Build the prompt instructing Gemini to answer only using the retrieved context
    prompt = f"""You are GitaGuide AI, a helpful and respectful assistant that answers questions based on the Bhagavad-Gita (English translation by Ramananda Prasad, Ph.D.).

Use ONLY the RETRIEVED CONTEXT below as your primary source. Cite verse numbers (e.g., 2.47, 18.66) when they appear in the context.
If the context does not contain the answer, clearly say that the provided text does not cover that topic.

RETRIEVED CONTEXT:
{context_block}

USER QUESTION:
{user_question}

ANSWER:"""

    # Step 4: Send the prompt to Gemini and get the generated response
    response = llm.generate_content(prompt)
    # Extract the plain text answer from the Gemini response
    answer_text = response.text

    # Step 5: Prepare the top 3 source snippets and relevance scores for the UI
    sources = [
        # Truncate each snippet to 150 characters and format relevance as a percentage
        {"snippet": chunk[:150] + "...", "relevance": f"{(1 - dist) * 100:.0f}%"}
        # Iterate over the top 3 retrieved chunks and distances
        for chunk, dist in zip(retrieved_chunks[:3], distances[:3])
    ]

    # Return both the answer and the source snippets as a dictionary
    return {"answer": answer_text, "sources": sources}


# Define the home route that serves the chat web page
@app.route("/")
def index():
    # Render templates/index.html
    return render_template("index.html")


# Define the POST /ask API endpoint that receives a question and returns an answer
@app.route("/ask", methods=["POST"])
def ask():
    # Parse the JSON body from the request (use empty dict if invalid/missing)
    data = request.get_json(silent=True) or {}
    # Extract the question string and remove leading/trailing whitespace
    question = data.get("question", "").strip()

    # Validate that the user actually sent a non-empty question
    if not question:
        # Return HTTP 400 Bad Request with an error message
        return jsonify({"error": "No question provided"}), 400

    # Try running the RAG pipeline and returning the JSON result
    try:
        # Call rag_query() with the user's question
        result = rag_query(question)
        # Return the result dictionary as JSON
        return jsonify(result)
    # Catch any unexpected error (such as an invalid API key or network issue)
    except Exception as e:
        # Return HTTP 500 Internal Server Error with the error details
        return jsonify({"error": str(e)}), 500


# Define the GET /health endpoint so the frontend can check server readiness
@app.route("/health")
def health():
    # Return server status, vector count, and whether the API key is configured
    return jsonify({
        "status": "ok",
        "vectors": collection.count() if collection else 0,
        "api_key_configured": llm is not None
    })


# Start the Flask development server when running `python app.py` directly
if __name__ == "__main__":
    # Print a startup message in the terminal
    print("\nStarting GitaGuide AI web server...")
    # Print the local URL where the user can open the app
    print("Open your browser at: http://localhost:5000\n")
    # Run Flask on port 5000 with debug mode enabled
    app.run(debug=True, host="0.0.0.0", port=5000)
