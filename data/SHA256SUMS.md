# Data checksums

FineWeb-Edu, `HuggingFaceFW/fineweb-edu`, config `sample/10BT`. `python -m lm.fineweb` downloads
these parquet files and writes the same table to `datasets/fineweb_edu/SOURCES.md`.

| file | SHA-256 |
|---|---|
| 000_00000.parquet | b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871 |
| 001_00000.parquet | 3fcf2dc69cd52503986276d3d2d26a8c356d0f2ea28a0de4fdbda8cf87755693 |
| 002_00000.parquet | 547ae182d132c9f06b6ce63149567208ea9f57630bfd9b1a2938e504f0c9ebd7 |
| 003_00000.parquet | 22184e6eb25759ddd97783751ffc73e1705dfa2542e630dae1f2a8bac8ee6ddb |
| 004_00000.parquet | 33557ddd87a07a4ae6fcaf7a4789c7b484e5cc0c273ca12a65b74200e6d8748b |
| 013_00000.parquet | b393f51fefab26cd6f4c8f65707c1924f6666c4961a0ebebe04bb57f7ec832de |

Tokenized files (GPT-2 BPE, uint16) that every run in this repo was trained and tested on:

```
d6d6dbf1a1bfe6f20ad2dd95d0b64dd948379510f6c98257b3e9c596630e0f7c  train.bin
44a667f3001af01d2e272bc0036e3424b385ab2bc952c723f7208b1df1772983  validation.bin
f9fbacb97c61250b847e84fd4721a4070d4ef76e1177970aad4e401da0e266f1  test.bin
```

Check them with `cd datasets/fineweb_edu && sha256sum train.bin validation.bin test.bin`.
