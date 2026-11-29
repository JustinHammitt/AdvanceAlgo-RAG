# Example evaluation

Which scientist developed the theory of general relativity?

Single example; Adaptive Chunking uses the paper metrics with a SQuAD candidate pool. Identical prompts reuse one model response.

Word-token metrics; N/A means no successful model response. Single-run timings.

| Method | B | Budget | Recall | Precision | Complete | EM | F1 | Tokens | Prep ms | Retrieval ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Query-Anchored | 128 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.000 | 0.187 |
| Fixed-Size | 128 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.027 | 0.031 |
| Adaptive-Chunking | 128 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 2463.048 | 0.027 |
| Query-Anchored | 128 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.000 | 0.112 |
| Fixed-Size | 128 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.019 | 0.014 |
| Adaptive-Chunking | 128 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.007 | 0.011 |
| Query-Anchored | 256 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.000 | 0.082 |
| Fixed-Size | 256 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.017 | 0.012 |
| Adaptive-Chunking | 256 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.580 | 0.018 |
| Query-Anchored | 256 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.000 | 0.090 |
| Fixed-Size | 256 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.018 | 0.013 |
| Adaptive-Chunking | 256 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.004 | 0.011 |
| Query-Anchored | 512 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.000 | 0.080 |
| Fixed-Size | 512 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.017 | 0.012 |
| Adaptive-Chunking | 512 | 512 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.546 | 0.018 |
| Query-Anchored | 512 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.000 | 0.088 |
| Fixed-Size | 512 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.019 | 0.013 |
| Adaptive-Chunking | 512 | 1024 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.004 | 0.010 |
| Query-Anchored | 32 | 64 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.000 | 0.079 |
| Fixed-Size | 32 | 64 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 0.018 | 0.016 |
| Adaptive-Chunking | 32 | 64 | 1.000 | 0.543 | 1 | 1.000 | 1.000 | 46 | 1863.206 | 0.035 |
