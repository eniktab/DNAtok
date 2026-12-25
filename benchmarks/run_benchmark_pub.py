
"""
DNATok Publication Benchmark Script
Compares end-to-end throughput (Tokenization -> GPU Embedding) of:
1. HuggingFace AutoTokenizer + Embedding Layer (Standard)
2. DNATok Fast Path (Optimized)

Usage:
    python run_benchmark_pub.py --model <model_name> --batch-sizes 16 128 1024 --seq-lens 1024 8192
"""

import sys
import os
import time
import argparse
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModel
import logging

# Ensure src is in path
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))
from dna_tokenizer import DNATok

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Benchmark")

def get_random_dna(batch_size, seq_len):
    """Generate random DNA sequences."""
    return ["".join(np.random.choice(list("ACGT"), seq_len)) for _ in range(batch_size)]

class MockEmbedder(torch.nn.Module):
    """Lightweight embedder wrapper to avoid loading full model weights if requested."""
    def __init__(self, tokenizer, embed_dim=768):
        super().__init__()
        self.tokenizer = tokenizer
        model_dim = embed_dim
        vocab_size = getattr(tokenizer, "vocab_size", 30000)
        # Random embedding matrix on GPU
        self.embeddings = torch.nn.Embedding(vocab_size, model_dim).cuda()
        self.model_max_length = getattr(tokenizer, "model_max_length", 10000)
    
    def embed_tokens(self, input_ids):
        return self.embeddings(input_ids)

def benchmark_native(model_embedder, tokenizer, seqs, batch_size, device="cuda"):
    """
    Measure Native HF path:
    1. Tokenize (CPU)
    2. Move IDs to Device
    3. Embed (GPU)
    """
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    # HF Tokenizer is often not batched efficiently for huge lists unless valid batch_size passed?
    # We simulate standard usage: tokenize batch -> tensor
    
    # We process in chunks to avoid OOM if batch_size is huge in argument, 
    # but here 'seqs' IS the batch.
    
    try:
        enc = tokenizer(
            seqs, 
            return_tensors="pt", 
            padding=True, 
            truncation=True, 
            max_length=len(seqs[0]) + 10 # Allow some buffer
        )
        ids = enc["input_ids"].to(device)
        with torch.no_grad():
            emb = model_embedder.embed_tokens(ids)
    except Exception as e:
        logger.error(f"Native failed: {e}")
        return 0.0
        
    torch.cuda.synchronize()
    return time.perf_counter() - start

def benchmark_dnatok(dnatok, seqs, batch_size, device="cuda"):
    """
    Measure DNATok path:
    1. DNATok (CPU -> GPU Pipelined or Bytes Path) -> Embedding
    """
    torch.cuda.synchronize()
    start = time.perf_counter()
    
    # DNATok handles batching internally if needed, but here we pass full batch
    # embed_from_strings yields batches. We just consume them.
    # We set emb_batch=batch_size to do it in one go if possible
    
    try:
         gen = dnatok.embed_from_strings(seqs, emb_batch=batch_size, device=device, path="auto")
         for _ in gen:
             pass
    except Exception as e:
        logger.error(f"DNATok failed: {e}")
        return 0.0

    torch.cuda.synchronize()
    return time.perf_counter() - start

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="None", help="Model name or 'None' for mock")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[32, 128, 512])
    parser.add_argument("--seq-lens", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--csv", type=str, default="benchmark_results.csv")
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        logger.warning("CUDA not available. Benchmarks will be slow/invalid.")
        device = "cpu"
    else:
        device = "cuda"

    # Setup Components
    if args.model == "None":
        logger.info("Using Dummy Tokenizer/Embedder")
        from transformers import PreTrainedTokenizerFast
        # Create a dummy fast tokenizer file if needed, or just use a mock object?
        # For simplicity, let's load a real one if possible, e.g. bert-base, 
        # but for DNA we want DNA chars.
        # Let's use a Mock for stability.
        class MockTok:
             def __init__(self):
                 self.vocab_size = 100
                 self.model_max_length = 100000
                 self.pad_token_id = 0
             def __call__(self, text, return_tensors=None, padding=None, truncation=None, max_length=None):
                 # Dummy
                 B = len(text)
                 L = len(text[0])
                 ids = torch.randint(1, 100, (B, L))
                 if return_tensors == "pt":
                     return {"input_ids": ids}
                 return {"input_ids": ids.tolist()}
        
        tokenizer = MockTok()
        model = MockEmbedder(tokenizer)
    else:
        logger.info(f"Loading {args.model}...")
        try:
             tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
             # We assume model has 'embed_tokens' or we wrap it
             # Try to load just config to get vocab size
             real_model = AutoModel.from_pretrained(args.model, trust_remote_code=True)
             if hasattr(real_model, "embed_tokens"):
                 model = real_model
             elif hasattr(real_model, "get_input_embeddings"):
                 # Create wrapper
                 emb_layer = real_model.get_input_embeddings()
                 class Wrapper:
                     def __init__(self, emb, tok):
                         self.emb = emb
                         self.tokenizer = tok
                         self.model_max_length = getattr(tok, "model_max_length", 10000)
                     def embed_tokens(self, ids): return self.emb(ids)
                 model = Wrapper(emb_layer, tokenizer)
             else:
                 model = MockEmbedder(tokenizer) # Fallback
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            return

    # DNATok Init
    dnatok = DNATok(model)
    dnatok.discover()
    logger.info(f"DNATok Fast Path: {dnatok.use_ids_path}")
    if dnatok.kmer_k: logger.info(f"K-mer Detected: k={dnatok.kmer_k}")

    results = []
    
    print(f"\n{'='*80}")
    print(f"{'Mode':<10} | {'Batch':<6} | {'SeqLen':<6} | {'Time(ms)':<8} | {'Tokens/s':<12} | {'Speedup':<8}")
    print(f"{'-'*80}")
    
    for B in args.batch_sizes:
        for L in args.seq_lens:
            # Generate Data
            seqs = get_random_dna(B, L)
            total_tokens = B * L
            
            # WARMUP
            for _ in range(args.warmup):
                benchmark_native(model, tokenizer, seqs, B, device)
                benchmark_dnatok(dnatok, seqs, B, device)
            
            # RUN NATIVE
            latencies_nat = []
            for _ in range(args.iters):
                lat = benchmark_native(model, tokenizer, seqs, B, device)
                latencies_nat.append(lat)
            avg_nat = np.mean(latencies_nat)
            
            # RUN DNATOK
            latencies_dna = []
            for _ in range(args.iters):
                lat = benchmark_dnatok(dnatok, seqs, B, device)
                latencies_dna.append(lat)
            avg_dna = np.mean(latencies_dna)
            
            # Stats
            tps_nat = total_tokens / avg_nat
            tps_dna = total_tokens / avg_dna
            speedup = avg_nat / avg_dna
            
            print(f"{'Native':<10} | {B:<6} | {L:<6} | {avg_nat*1000:<8.2f} | {tps_nat:<12.2e} | 1.00x")
            print(f"{'DNATok':<10} | {B:<6} | {L:<6} | {avg_dna*1000:<8.2f} | {tps_dna:<12.2e} | {speedup:<8.2f}x")
            
            results.append({
                "Batch": B, "SeqLen": L, "Method": "Native", "Time_s": avg_nat, "Tokens_per_sec": tps_nat
            })
            results.append({
                "Batch": B, "SeqLen": L, "Method": "DNATok", "Time_s": avg_dna, "Tokens_per_sec": tps_dna, "Speedup": speedup
            })

    # Save
    df = pd.DataFrame(results)
    df.to_csv(args.csv, index=False)
    logger.info(f"Results saved to {args.csv}")

if __name__ == "__main__":
    main()
