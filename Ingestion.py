import chromadb 
from sentence_transformers import SentenceTransformer

#Read the data 
with open("data.txt" , "r") as file :
    text = file.read();

#split data into chunkks 
chunks = text.split("\n")

#load embedding model 
model = SentenceTransformer("all-MiniLM-L6-v2")

#convert chunks into embeddings 
embeddings = model.encode(chunks).tolist()

#create vector database 
client = chromadb.Client();

collection = client.create_collection('my_document')

#store data and embeddings 
collection.add(
    documents = chunks,
    embeddings = embeddings,
    ids = [str(i) for i in range(len(chunks))]
)

print("Data successfully stored !")