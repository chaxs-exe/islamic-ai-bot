import os, json, faiss, numpy as np, torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm

EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
LLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
CHUNK_SIZE = 512
TOP_K = 5

class IslamRAG:
    def __init__(self, data_dir="data", embed_dir="embeddings"):
        self.data_dir = data_dir
        self.embed_dir = embed_dir
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
        self.llm = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=torch.float32, device_map="cpu")
        self.index = None
        self.chunks = []
        self.load_or_build_index()

    def load_texts(self):
        texts = []
        for fname in os.listdir(self.data_dir):
            if fname.endswith((".txt", ".json")):
                path = os.path.join(self.data_dir, fname)
                with open(path, "r", encoding="utf-8") as f:
                    raw = f.read()
                    for i in range(0, len(raw), CHUNK_SIZE):
                        texts.append({"text": raw[i:i+CHUNK_SIZE], "source": fname})
        return texts

    def build_index(self):
        print("Loading texts...")
        self.chunks = self.load_texts()
        print(f"{len(self.chunks)} chunks.")

        print("Computing embeddings...")
        embeddings = self.embedder.encode(
            [c["text"] for c in self.chunks],
            batch_size=16,
            show_progress_bar=True,
            normalize_embeddings=True
        ).astype(np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        os.makedirs(self.embed_dir, exist_ok=True)
        faiss.write_index(self.index, os.path.join(self.embed_dir, "faiss.index"))
        with open(os.path.join(self.embed_dir, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        print("Index built & saved.")

    def load_or_build_index(self):
        index_path = os.path.join(self.embed_dir, "faiss.index")
        chunks_path = os.path.join(self.embed_dir, "chunks.json")
        if os.path.exists(index_path) and os.path.exists(chunks_path):
            print("Loading existing index...")
            self.index = faiss.read_index(index_path)
            with open(chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
        else:
            self.build_index()

    def retrieve(self, query: str):
        q_emb = self.embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        D, I = self.index.search(q_emb, TOP_K)
        results = []
        for dist, idx in zip(D[0], I[0]):
            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "score": float(dist)
            })
        return results

    def answer(self, query: str) -> str:
        retrieved = self.retrieve(query)
        context = "\n\n".join(
            f"[{c['source']}]: {c['text']}" for c in retrieved
        )

        system_prompt = (
            "You are a knowledgeable Muslim scholar. Answer ONLY using the provided Islamic sources. "
            "If the sources do not contain the answer, say “I cannot find a clear answer in the provided texts.” "
            "Keep the answer concise, polite, and in the language of the user query."
        )

        prompt = (
            f"{system_prompt}\n\n"
            f"### Sources:\n{context}\n\n"
            f"### Question:\n{query}\n\n"
            f"### Answer:"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)
        output = self.llm.generate(
            **inputs,
            max_new_tokens=300,
            temperature=0.2,
            do_sample=True,
            pad_token_id=self.tokenizer.eos_token_id
        )
        answer = self.tokenizer.decode(output[0], skip_special_tokens=True)
        answer = answer.split("### Answer:")[-1].strip()
        return answer, retrieved
