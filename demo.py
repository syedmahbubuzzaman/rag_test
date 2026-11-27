"""CLI walkthrough: python demo.py path/to/file.pdf "your question" """
import sys
import time

from rag import RAGRetriever
from rag.generator import generate_answer

if len(sys.argv) < 3:
    sys.exit('usage: python demo.py <file> "<question>"')

r = RAGRetriever(verbose=True)
r.ingest([sys.argv[1]])
print()
hits = r.query(sys.argv[2], k=5)
print("\n[answer]")
start = time.perf_counter()
print(generate_answer(sys.argv[2], [h.chunk for h in hits]))
print(f"\n[ollama response time] {time.perf_counter() - start:.2f} s")
