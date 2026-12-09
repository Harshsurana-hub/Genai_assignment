from pypdf import PdfReader

def load_pdf(path):
    reader = PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

if __name__ == "__main__":
    text = load_pdf("/Users/sauravkumar/Desktop/Coding/GenAi/3Dec_/sample pdf/sample.pdf")
    print(text[:300])  # Print the first 300 characters of the extracted text\








    