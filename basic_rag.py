from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

#Data Reading!
with open("data.txt", "r", encoding="utf-8") as file:
    content = file.read()
    
#Data Chunking
chunks = []
chunkSize = 500
overlap = 50
start = 0
while start < len(content):

    end = start + chunkSize
    chunks.append(content[start:end:])
    start += (chunkSize - overlap)

#Embedding the chunks
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

embeddings = model.encode(chunks)

#print(len(embeddings))
#print(embeddings[0].shape)

#Partial local Storage for the embeddings
knowledge_base = []

for chunk, embedding in zip(chunks, embeddings):

    knowledge_base.append(
        {
            "chunk": chunk,
            "embedding":embedding
        }
    )

#print(knowledge_base)

#Query encoding!

query = input("Enter the query!")
query_embedding = model.encode(query)

#print(query_embedding)

#Similarity search

scores = []

for item in knowledge_base:

    similarity = cosine_similarity([query_embedding], [item["embedding"]])[0][0]
    scores.append((similarity, item["chunk"]))

scores.sort(reverse=True)

#for i in scores:
#    print(f'score: {i[0]} \n chunk: {i[1]}')


top_k = 3

top_chunks = scores[:top_k]

#context augmentation 
context = "\n\n".join(
    chunk for score, chunk in top_chunks
)


#print(context)

#prompt
prompt = prompt = f"""
You are a helpful assistant.

Answer the question using the provided context.

If the answer is not found in the context,
say that you do not have enough information.

Context:
{context}

Question:
{query}

Answer:
"""

client = genai.Client(
    api_key = os.getenv("GEMINI_API_KEY")
)

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=prompt
)


print(response.text)