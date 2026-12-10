# Import regular expressions module for text pattern cleaning
import re
# Import Path to handle file paths cleanly across operating systems
from pathlib import Path
# Import PdfReader from pypdf to read pages from the PDF file
from pypdf import PdfReader

# Get the folder where this script is located
BASE_DIR = Path(__file__).resolve().parent

# Set the path to the source Bhagavad-Gita PDF on the Desktop
PDF_PATH = Path("/Users/harshsurana/Desktop/bhagavad-gita-in-english-source-file.pdf")

# Set the output path where the cleaned plain text will be saved
OUTPUT_PATH = BASE_DIR / "cleaned_bhagavad_gita.txt"


# Define a helper function to clean raw text extracted from the PDF
def clean_text(raw_text: str) -> str:
    # Remove recurring "International Gita Society" header lines and page numbers
    text = re.sub(r"(?m)^\s*\d*\s*International Gita Society\s*\d*\s*$", "", raw_text)
    # Remove recurring "Bhagavad-Gita" header lines and page numbers
    text = re.sub(r"(?m)^\s*\d*\s*Bhagavad-Gita\s*\d*\s*$", "", text)

    # Remove Unicode replacement characters if any appeared during PDF extraction
    text = text.replace("\ufffd", "")
    # Join words that were split across two lines with a hyphen (e.g., "non-\nviolence")
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)

    # Replace multiple spaces or tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3 or more newlines into a single blank line between paragraphs
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    # Remove leading and trailing whitespace and return the cleaned text
    return text.strip()


# Define the main function that runs the PDF extraction pipeline
def main():
    # Check if the PDF file actually exists before trying to open it
    if not PDF_PATH.exists():
        # Stop the program with a clear error message if the PDF is missing
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    # Print which PDF file is being read
    print(f"Reading PDF: {PDF_PATH}")
    # Load the PDF file using PdfReader
    reader = PdfReader(str(PDF_PATH))
    # Print the total number of pages found in the PDF
    print(f"Total pages: {len(reader.pages)}")

    # Create an empty list to store text from each relevant page
    all_pages = []
    # Loop through every page in the PDF along with its 0-based page index
    for idx, page in enumerate(reader.pages):
        # Skip the Table of Contents (pages 1-4) and the last promo page (page 53)
        if idx < 4 or idx >= 52:
            # Move on to the next page without adding this one
            continue
        # Extract text from the current page (use empty string if None is returned)
        page_text = page.extract_text() or ""
        # Append the extracted page text to our list
        all_pages.append(page_text)

    # Join all extracted page strings into one large string separated by newlines
    raw_text = "\n".join(all_pages)
    # Call our clean_text function to remove headers, hyphens, and extra spaces
    cleaned = clean_text(raw_text)

    # Open the output file in write mode with UTF-8 encoding
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        # Write the cleaned text to the file
        f.write(cleaned)

    # Print a confirmation message when cleaning is finished
    print("PDF cleaning completed!")
    # Print the character count before cleaning
    print(f"Original characters : {len(raw_text)}")
    # Print the character count after cleaning
    print(f"Cleaned characters  : {len(cleaned)}")
    # Print the full path where the cleaned file was saved
    print(f"Saved at            : {OUTPUT_PATH}")


# Run main() only when this file is executed directly (not when imported)
if __name__ == "__main__":
    # Start the PDF cleaning process
    main()
