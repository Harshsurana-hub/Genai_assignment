// Get the scrollable container where chat messages are displayed
const chatMessages = document.getElementById("chat-messages");
// Get the chat form element
const chatForm = document.getElementById("chat-form");
// Get the textarea where the user types their question
const chatInput = document.getElementById("chat-input");
// Get the submit button so we can disable it while waiting for a reply
const sendButton = document.getElementById("send-button");
// Get the Clear button in the header
const clearBtn = document.getElementById("clear-btn");
// Get the status indicator dot in the sidebar
const statusDot = document.getElementById("status-dot");
// Get the status text label in the sidebar
const statusText = document.getElementById("status-text");

// Define an async function to check if the backend, vector DB, and API key are ready
async function checkHealth() {
  // Try fetching the /health endpoint from Flask
  try {
    // Send a GET request to /health
    const res = await fetch("/health");
    // Parse the JSON response body
    const data = await res.json();
    // Check if both vectors are loaded and the Gemini API key is set
    if (data.vectors > 0 && data.api_key_configured) {
      // Turn the status dot green
      statusDot.classList.add("ready");
      // Show how many chunks are loaded in ChromaDB
      statusText.textContent = `Ready (${data.vectors} chunks)`;
    // Handle the case where vectors exist but the API key is still missing
    } else if (data.vectors > 0) {
      // Turn the status dot red
      statusDot.classList.add("error");
      // Remind the user to add their API key
      statusText.textContent = "Add GEMINI_API_KEY in .env";
    // Handle the case where ChromaDB has no vectors yet
    } else {
      // Turn the status dot red
      statusDot.classList.add("error");
      // Remind the user to run store_vectors.py
      statusText.textContent = "Run store_vectors.py first";
    }
  // Catch network errors when the Flask server is not reachable
  } catch {
    // Turn the status dot red
    statusDot.classList.add("error");
    // Show offline status
    statusText.textContent = "Server offline";
  }
}

// Define a helper function to add a user or bot message bubble to the chat
function appendMessage(text, role, sources = []) {
  // Find the initial welcome card if it is still on screen
  const welcome = document.getElementById("welcome-card");
  // Remove the welcome card once the conversation starts
  if (welcome) welcome.remove();

  // Create a new div element for the message bubble
  const div = document.createElement("div");
  // Set CSS classes ("message user" or "message bot")
  div.className = `message ${role}`;
  // Set the text content safely (prevents HTML injection)
  div.textContent = text;

  // If this is a bot reply with retrieved passages, render the sources section
  if (role === "bot" && sources.length > 0) {
    // Create a container for the retrieved source snippets
    const srcWrap = document.createElement("div");
    // Apply the .sources CSS class
    srcWrap.className = "sources";
    // Create a bold heading for the sources list
    const title = document.createElement("strong");
    // Set the heading text
    title.textContent = "Retrieved passages:";
    // Add the heading inside the sources container
    srcWrap.appendChild(title);

    // Loop through each retrieved source snippet
    sources.forEach((s) => {
      // Create a box for this single source snippet
      const item = document.createElement("div");
      // Apply the .source-item CSS class
      item.className = "source-item";
      // Show the relevance percentage and snippet text
      item.textContent = `[${s.relevance}] ${s.snippet}`;
      // Append this snippet to the sources container
      srcWrap.appendChild(item);
    });

    // Attach the sources container to the bot message bubble
    div.appendChild(srcWrap);
  }

  // Add the new message bubble to the chat messages area
  chatMessages.appendChild(div);
  // Scroll to the bottom so the latest message is visible
  chatMessages.scrollTop = chatMessages.scrollHeight;
  // Return the created element (used to remove the loading indicator later)
  return div;
}

// Define an async function to send a question to /ask and display the reply
async function askQuestion(question) {
  // Show the user's question in the chat immediately
  appendMessage(question, "user");
  // Show a temporary loading message while waiting for Gemini
  const loadingMsg = appendMessage("Searching Bhagavad-Gita...", "bot");
  // Disable the Send button to prevent duplicate submissions
  sendButton.disabled = true;

  // Try sending the POST request to /ask
  try {
    // Send the question as JSON to the Flask /ask endpoint
    const res = await fetch("/ask", {
      // Use HTTP POST
      method: "POST",
      // Tell the server we are sending JSON
      headers: { "Content-Type": "application/json" },
      // Convert the question object into a JSON string
      body: JSON.stringify({ question })
    });
    // Parse the JSON response from the server
    const data = await res.json();
    // Remove the temporary loading message
    loadingMsg.remove();

    // Check if the server returned an error field
    if (data.error) {
      // Display the error message in the chat
      appendMessage(`Error: ${data.error}`, "bot");
    // Otherwise display the generated answer and retrieved source snippets
    } else {
      // Render the bot's answer and sources
      appendMessage(data.answer, "bot", data.sources || []);
    }
  // Catch any network or parsing error
  } catch (err) {
    // Remove the temporary loading message
    loadingMsg.remove();
    // Display the network error in the chat
    appendMessage(`Network error: ${err.message}`, "bot");
  // Always re-enable the Send button and refocus the input box
  } finally {
    // Re-enable the Send button
    sendButton.disabled = false;
    // Put the cursor back in the textarea
    chatInput.focus();
  }
}

// Listen for form submission (clicking Send or pressing Enter)
chatForm.addEventListener("submit", (event) => {
  // Stop the browser from reloading the page
  event.preventDefault();
  // Read and trim the user's input text
  const question = chatInput.value.trim();
  // Do nothing if the input is empty
  if (!question) return;
  // Clear the textarea after reading the question
  chatInput.value = "";
  // Send the question to the backend
  askQuestion(question);
});

// Listen for key presses inside the textarea to support Enter-to-submit
chatInput.addEventListener("keydown", (event) => {
  // Check if Enter was pressed without holding Shift (Shift+Enter adds a newline)
  if (event.key === "Enter" && !event.shiftKey) {
    // Prevent inserting a newline when submitting
    event.preventDefault();
    // Skip submission if the user is still composing characters with an IME
    if (event.isComposing || event.keyCode === 229) {
      // Exit early so IME conversion is not interrupted
      return;
    }
    // Trigger the form's submit event
    chatForm.requestSubmit();
  }
});

// Attach click handlers to every sample question button in the sidebar
document.querySelectorAll(".quick-btn").forEach((btn) => {
  // When a sidebar button is clicked, ask its preset question
  btn.addEventListener("click", () => {
    // Read the preset question from the data-q attribute
    const q = btn.getAttribute("data-q");
    // Send the preset question if it exists
    if (q) askQuestion(q);
  });
});

// Listen for clicks on the Clear button
clearBtn.addEventListener("click", () => {
  // Clear all messages from the chat window
  chatMessages.innerHTML = "";
});

// Run the health check as soon as the page loads
checkHealth();
