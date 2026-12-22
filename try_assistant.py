from app.assistant import MODEL, ask

QUESTIONS = [
    "How many hours can a driver work per day?",
    "How long does express delivery take?",
    "What's the capital of France?",  # off-topic: the assistant should refuse
]

print(f"Model: {MODEL}\n")
for question in QUESTIONS:
    answer, seconds, tokens = ask(question)
    print(f"Q: {question}")
    print(f"A: {answer}")
    print(f"   time: {seconds:.2f}s | tokens: {tokens}\n")
