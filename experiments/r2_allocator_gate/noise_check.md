| config | block size | liveness | metric | mean | sd | min | max | n |
|---|---|---|---|---|---|---|---|---|
| rkv1024 | 16 | none run=1 | correct per kstep (sat.) | 5.23 | 0.13 | 5.02 | 5.42 | 6 |
| rkv1024 | 16 | none run=1 | mean concurrency | 23.95 | 0.12 | 23.77 | 24.10 | 6 |
| rkv1024 | 64 | none run=32 | correct per kstep (sat.) | 5.55 | 0.16 | 5.29 | 5.78 | 6 |
| rkv1024 | 64 | none run=32 | mean concurrency | 25.38 | 0.17 | 25.16 | 25.65 | 6 |
| rkv1024 | 64 | repack run=1 | correct per kstep (sat.) | 7.12 | 0.24 | 6.71 | 7.38 | 6 |
| rkv1024 | 64 | repack run=1 | mean concurrency | 31.72 | 0.11 | 31.55 | 31.82 | 6 |
| fullkv | 16 | full run=1 | correct per kstep (sat.) | 2.73 | 0.08 | 2.62 | 2.87 | 6 |
| fullkv | 16 | full run=1 | mean concurrency | 8.24 | 0.14 | 8.10 | 8.53 | 6 |
