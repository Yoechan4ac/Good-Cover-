# Good Cover binary format, version 1

[Guide](codec.en.md) · [日本語の使い方](codec.md) · [Reader and writer](../goodcover/codec.py)

Integers and IEEE floating-point numbers are little-endian. Arrays are contiguous in C order. All lengths count bytes unless stated otherwise. There is no implicit alignment. Both file types end with 32 raw bytes of SHA-256 over every preceding byte. This checks accidental corruption. It does not authenticate a sender. A decoder must reject unsupported versions, truncated or trailing data, incompatible shapes and invalid chart indices. See [the binary reader](../goodcover/_binary.py).

## GCZ1 array

The fixed header uses Python `struct` layout `<4s4Bd3H2I`. Variable fields follow in the order below.

| Field | Encoding | Meaning |
|---|---|---|
| magic | 4 bytes | ASCII GCZ1 |
| rank | u8 | 1 through 32 |
| item size | u8 | 2, 4 or 8 bytes per reconstructed float |
| bits | u8 | 2 through 16 per latent coordinate |
| route | u8 | 0 auto, 1 best, 2 gate, 3 refine. Informational |
| tolerance | f64 | Zero for no residual stream, otherwise positive finite per-scalar limit |
| K, L, H | 3 × u16 | Chart count, latent width, hidden width. H = 0 denotes a linear model |
| decoder length, names length | 2 × u32 | Zero indicates external decoder or no column names |
| shape | rank × u64 | Positive axis lengths. The last one is D, the feature width |
| decoder digest | 32 bytes | SHA-256 of the exact decoder record required by this file |
| names | names length | Optional UTF-8 JSON array of D unique column names |
| decoder | decoder length | Optional decoder record below |
| blocks | variable | Consecutive groups of feature vectors |
| checksum | 32 bytes | Whole-file integrity check as above |

Flatten leading axes in C order, giving N vectors of D features. When rank is one, N = 1. Block capacity is `min(16384, 1048576 // max(D, H))`. Every block except the last is full. Its row count n is implicit. The variable body contains the following fields in order.

1. Chart IDs in `[0, K)` as an unsigned plane record with n rows, one column and `(K-1).bit_length()` bits. For K = 1 this field is empty.
2. Low and step arrays as `2 × L` float64 values. A zero step denotes a constant coordinate.
3. Latent codes as a plane record with n rows, L columns and the header bit depth. Reconstruct latent values with `z = low + q * step`.
4. Only for positive tolerance, read one byte for residual control. Zero means no correction. For nonzero control, low seven bits give a width from 1 to 32. Read one unsigned plane record with n rows and D columns. Undo ZigZag with `signed = (u >> 1) ^ -(u & 1)` in a sufficiently wide signed type. Add `signed * ((2 - 2e-6) * tolerance / (1 << (control >> 7)))` to the decoded values in original units, then cast to the target float type.

### Plane records

For a matrix with n rows and c columns, flatten by **column**. Store one bit plane at a time from least to most significant bit. The first element uses bit zero of byte zero. Pad the last byte of each plane with zero bits. Raw length is `width * ceil(n*c/8)`.

A zero-width record consumes no bytes. Otherwise a u32 gives the number of stored bytes. If the number equals the raw length, read raw planes. If smaller, decode one zlib stream to exactly the raw length. Reject larger lengths, unterminated streams, trailing compressed data and over-expansion.

### Decoder record

The prefix is `<4s4H` with magic GCD1 or GCH1, followed by D, L, K and H. Then read two D-vectors of float64 for the normalization center and strictly positive scale, followed by a K × D array of float32 chart offsets.

- For H = 0, magic is GCD1. The remaining weights are a float16 basis of shape K × L × D. For chart i, normalized reconstruction is `z @ basis[i] + offset[i]`.
- For H > 0, read arrays of shapes `(K,L,H)`, `(K,H)`, `(K,H,D)`, `(K,D)`. They are float32 for GCD1 and float16 for GCH1. They represent W2, b2, W3 and b3 in order. For chart i, normalized reconstruction is `tanh(z @ W2[i] + b2[i]) @ W3[i] + b3[i] + offset[i]`.

Compute in float64 and map back using `normalized * scale + center`. Apply residuals after this step. The reference writer normally stores embedded CAE layers in half precision. It falls back to full precision if the finite parameters exceed the half-precision range. External decoding uses the complete GCD1 record from the model. Thus an embedded archive and an external-model archive may have different decoder digests and slightly different errors.

## GCM1 portable model

Start with ASCII GCM1 and a GCD1 decoder record. A linear model uses its transposed basis as an encoder, so no other weights follow. A neural model appends these fields.

1. A u16 vertex count V, followed by V u16 chart indices. Each chart occurs at least once.
2. Four float32 encoder arrays with shapes `(K,D,H)`, `(K,H)`, `(K,H,L)`, `(K,L)`. Center the normalized observation at the chart offset, apply an affine map, tanh, then the second affine map.
3. Six float32 gate arrays with shapes `(64,D)`, `(64,)`, `(64,64)`, `(64,)`, `(V,64)`, `(V,)`. Gate weights use PyTorch's output-by-input order. The two hidden layers use tanh. Sum softmax probabilities by assigned chart.

Both modes then store a u32 name length, optional UTF-8 JSON column names and the final checksum. Names are optional on both models and observations. They must match in order when both are present. The format stores numerical weights and metadata. Python object deserialization is confined to the separate importer for trusted original ChartAE checkpoints.

## Limits and reference tests

The reference implementation accepts up to 65,535 input features, 4,096 charts and 256 MiB of model data. Practical memory and fitting costs may impose much smaller usable sizes. Output is capped at 1 GiB by default. The tests cover bit ordering, residual rounding, singleton axes, mismatched models, corruption, expansion limits and independent decoding. See [format tests](../tests/test_codec.py), [file tests](../tests/test_files.py) and [model tests](../tests/test_training.py).
