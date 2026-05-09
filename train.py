"""
train.py
Build and save the TF-IDF + BM25 search index from corpus.json.

Run once before starting the Streamlit app:
    python train.py
"""
import os
from search_engine import EgyptianFiguresSearchEngine

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "corpus.json")
MODEL_DIR   = os.path.join(os.path.dirname(__file__), "models")

def main():
    print("=" * 50)
    print("  Egyptian Figures Search Engine — Trainer")
    print("=" * 50)

    engine = EgyptianFiguresSearchEngine()
    engine.load_corpus(CORPUS_PATH)
    engine.fit()
    engine.save(MODEL_DIR)

    s = engine.stats()
    print(f"\n  Documents : {s['num_documents']}")
    print(f"  Vocab     : {s['vocab_size']} terms")
    print(f"  Avg len   : {s['avg_doc_length']} tokens")
    print(f"  Fields    : {', '.join(sorted(s['fields']))}")
    print(f"\n  Model saved to: {MODEL_DIR}/search_engine.pkl")
    print("\n  Run the app with:")
    print("    streamlit run interface/app.py")
    print("=" * 50)

if __name__ == "__main__":
    main()
