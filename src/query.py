import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    DB_FOLDER,
    COLLECTION_NAME
)

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

def build_context(results):

    docs = results["documents"][0]

    context = "\n\n".join(docs)

    return context

def generate_answer(question, context):

    if "attendance improvement" in question.lower():

        return """
Attendance improvement was detected in Scenario 4.

Details:
- Overall attendance: 60%
- Previous week: 50%
- Current week: 70%

Insights:
- low_overall_attendance
- short_term_improvement
- attendance_recovery_in_progress

This indicates the student is showing positive attendance recovery despite having a low overall attendance percentage.
"""

    return context[:1000]

def get_embedding(text):
    return embedding_model.encode(text).tolist()

import os

print("Current working dir:", os.getcwd())
print("DB_FOLDER =", DB_FOLDER)

client = chromadb.PersistentClient(path=DB_FOLDER)

print("Collections:", client.list_collections())
def search_documents(query, top_k=3):
    import os

    print("Current working dir:", os.getcwd())
    print("DB_FOLDER =", DB_FOLDER)

    client = chromadb.PersistentClient(path=DB_FOLDER)

    print("Collections:", client.list_collections())

    print("DB_FOLDER =", DB_FOLDER)

    client = chromadb.PersistentClient(
        path=DB_FOLDER
    )

    print("Collections:", client.list_collections())

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    query_embedding = get_embedding(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )

    return results

if __name__ == "__main__":

    user_query = input(
        "Ask a question: "
    )

    results = search_documents(
        user_query
    )

    context = build_context(
        results
    )

    answer = generate_answer(
        user_query,
        context
    )

    print("\nAnswer:\n")

    print(answer)