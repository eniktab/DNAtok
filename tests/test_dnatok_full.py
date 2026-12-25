
import unittest
import torch
import numpy as np
import sys
import os

# Adapt path to import from src
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))
# If installed as package
try:
    from dna_tokenizer import DNATok
except ImportError:
    sys.path.append("../src")
    from dna_tokenizer import DNATok

class MockTokenizer:
    def __init__(self, vocab=None):
        self.vocab = vocab or {"A":1,"C":2,"G":3,"T":4,"N":0}
        self.pad_token_id = 0
        self.model_max_length = 100
        # Optional: verify 'tokenize' isn't needed if encode is present
        
    def encode(self, text, add_special_tokens=False):
        # Return object with .ids attribute to mimic some tokenizers
        class Out:
            def __init__(self, ids): self.ids = ids
        
        ids = [self.vocab.get(c, 0) for c in text]
        return Out(ids)
    
    def __call__(self, text, **kwargs):
        # Return dict with input_ids tensor
        if isinstance(text, list):
            ids = [[self.vocab.get(c, 0) for c in t] for t in text]
            return {"input_ids": torch.tensor(ids)}
        else:
            ids = [self.vocab.get(c, 0) for c in text]
            return {"input_ids": torch.tensor([ids])}

    def token_to_id(self, t):
        return self.vocab.get(t)
    
    def get_vocab(self):
        return self.vocab

    def convert_tokens_to_ids(self, t):
        return self.vocab.get(t)

class MockEmbedder:
    def __init__(self, tok):
        self.tokenizer = tok
        self.embed_dim = 16
        self.model_max_length = 100
    
    def embed_tokens(self, input_ids, **kwargs):
        # Dummy embedding: (value * 1.0) repeated
        B, T = input_ids.shape
        return input_ids.unsqueeze(-1).repeat(1, 1, self.embed_dim).float()

class MockKmerTokenizer(MockTokenizer):
    def __init__(self, k=3):
        super().__init__()
        self.k = k
        self.vocab = {"A": 1, "C": 2, "G": 3, "T": 4, "N": 5, "<pad>": 0}
        self.pad_token_id = 0
    
    def __call__(self, text, **kwargs):
        if isinstance(text, str):
            text = [text]
        ids_list = []
        for t in text:
            row = []
            i = 0
            while i < len(t):
                chunk = t[i:i+self.k]
                if len(chunk) == self.k:
                    # Mock ID: sum of ascii values logic (deterministic)
                    # A=65 ... but let's just use simple deterministic logic
                    # A=1, C=2...
                    val = sum(self.vocab.get(c, 0) for c in chunk)
                    row.append(100 + val) 
                    i += self.k
                else:
                    # Trailing or broken
                    for c in chunk:
                        row.append(self.vocab.get(c, 0))
                    i += len(chunk)
            ids_list.append(row)
        
        # Padding logic if requested?
        if kwargs.get('padding') and kwargs.get('max_length'):
            limit = kwargs.get('max_length')
            for row in ids_list:
                if len(row) < limit:
                    row.extend([self.pad_token_id]*(limit-len(row)))
        
        if kwargs.get('return_tensors') == "pt":
            return {"input_ids": torch.tensor(ids_list, dtype=torch.long)}
        return {"input_ids": ids_list}

    def encode(self, text, **kwargs):
        out = self.__call__(text, **kwargs)
        if isinstance(out, dict):
             return out["input_ids"][0]
        return out["input_ids"][0]

class TestDNATok(unittest.TestCase):
    def test_init_and_discover(self):
        """Test basic discovery of char-level tokenizer"""
        tok = MockTokenizer()
        embedder = MockEmbedder(tok)
        
        dnatok = DNATok(embedder)
        dnatok.discover()
        
        self.assertTrue(dnatok.use_ids_path)
        self.assertIsNotNone(dnatok.ascii_lut)
        # Check 'A' maps to 1
        self.assertEqual(dnatok.ascii_lut[ord('A')], 1)
        self.assertEqual(dnatok.ascii_lut[ord('N')], 0)

    def test_correctness_ids_path(self):
        """Test embedding correctness via IDs path"""
        tok = MockTokenizer()
        embedder = MockEmbedder(tok)
        dnatok = DNATok(embedder)
        dnatok.discover()
        dnatok.token_len = None # Disable padding for this check
        
        seqs = ["ACGT", "AGCT"]
        
        # Test encode_batch_to_ids correctness
        # DNATok might expose encode_batch_to_ids (if public) or we skip to embed
        try:
            ids = dnatok.encode_batch_to_ids(seqs)
            self.assertEqual(ids.shape, (2, 4))
            self.assertEqual(ids[0, 0].item(), 1) # A
            self.assertEqual(ids[1, 1].item(), 3) # G
        except AttributeError:
             pass

        # Use bytes path (CPU fallback if no CUDA, but logic similar)
        # Note: embed_from_strings attempts to use bytes path if CUDA available.
        # We can test internal _map_ascii_bytes_to_ids logic if we mock CUDA or run on CPU with modified code but let's stick to public API.
        
        # Verify IDs path output
        # embed_from_strings -> auto -> ids (on CPU)
        res_iter = dnatok.embed_from_strings(seqs, emb_batch=2, device="cpu", path="ids")
        res = list(res_iter)
        self.assertEqual(len(res), 1)
        emb = res[0]
        
        # input "ACGT" -> [1,2,3,4] -> embed -> [1,2,3,4]...
        # Check first seq values (mock embedder return input_ids repeated)
        self.assertTrue(torch.allclose(emb[0, 0, 0], torch.tensor(1.0)))
        self.assertTrue(torch.allclose(emb[0, 1, 0], torch.tensor(2.0)))

    def test_kmer_detection_and_equivalence(self):
        """Test K-mer structure detection and equivalence"""
        k = 3
        tok = MockKmerTokenizer(k=k)
        embedder = MockEmbedder(tok)
        
        dnatok = DNATok(embedder)
        dnatok.discover()
        
        # Disable padding for equivalence check, otherwise encode_batch_to_ids 
        # will pad to model_max_length (100) whereas tok.encode returns 2 tokens.
        dnatok.token_len = None 
        
        self.assertEqual(dnatok.kmer_k, k)
        self.assertTrue(dnatok.use_ids_path)
        
        # Test equivalence
        seq = "ACG" * 2 # 6 chars -> 2 tokens
        ids_native = tok.encode(seq)
        if hasattr(ids_native, 'tolist'): ids_native = ids_native.tolist()
        
        # Helper encode
        ids_helper = dnatok.encode_batch_to_ids([seq])[0].tolist()
        
        self.assertEqual(ids_native, ids_helper, "K-mer encoding mismatch")

    def test_padding_logic(self):
        """Test padding logic (left pad or right pad depending on config)"""
        tok = MockTokenizer()
        embedder = MockEmbedder(tok)
        
        dnatok = DNATok(embedder)
        dnatok.discover()
        
        # Explicitly set token_len logic AFTER discover (which might overwrite it)
        dnatok.id_pad = 99 
        dnatok.token_len = 10 
        
        # Check that internal device padding uses the new token_len
        ids_dev = torch.tensor([[1,2,3,4]], dtype=torch.long)
        padded = dnatok._pad_device(ids_dev, 4, torch.device("cpu"))
        
        self.assertEqual(padded.shape, (1, 10))
        # Check result: right aligned, left padded with 99
        self.assertEqual(padded[0, -1].item(), 4)
        self.assertEqual(padded[0, 0].item(), 99)

if __name__ == '__main__':
    unittest.main()
