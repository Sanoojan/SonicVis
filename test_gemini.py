from google import genai

# The client gets the API key from the environment variable `GEMINI_API_KEY`.
client = genai.Client(api_key="AIzaSyD_GX-DiBGUsF8e-mmaVrzi_CoEIxMgze4")

response = client.models.generate_content(
    model="gemini-2.5-flash", contents="Create 10 prompts related to dogs barking"
)

print(response.text)