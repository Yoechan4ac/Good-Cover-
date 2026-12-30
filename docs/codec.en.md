# Compress and reconstruct feature tensors

[日本語](codec.md) · **English** · [Format](format.md) · [Evaluation CSV](../benchmarks/summary.csv)

The last axis contains features. A tensor of shape `(32, 64, 128)` contains 2,048 vectors of width 128. Good Cover codes the vectors in row-major order and restores all axes, including singletons. Duplicate rows are preserved. **Compression is lossy. Keep the original until the quality is acceptable for your task.**

## Quick start

Use a Python 3.12 virtual environment in the repository root. Install just `.` for NumPy inference, `".[train]"` for local PCA training, or `".[cae]"` for the complete workflow.

~~~sh
python -m pip install ".[cae]"
python examples/make_features.py --out demo_run
python -m goodcover train demo_run/train.npy --method cae -o demo_run/model.gcm --report demo_run/train.json
python -m goodcover compress demo_run/features.npy -m demo_run/model.gcm -o demo_run/features.gcz --max-error 0.01 --report demo_run/metrics.json
python -m goodcover inspect demo_run/features.gcz
python -m goodcover decompress demo_run/features.gcz -o demo_run/restored.npy
python -m goodcover compare demo_run/features.npy demo_run/restored.npy
~~~

Use fresh output names. `--force` allows replacing an existing output. The GUI is available in Japanese via `python -m goodcover gui` with Tk installed. The Windows build script also bundles the CPU training components.

## Choose a model

- The default `linear` model uses local principal components on the empirical cover. It searches sizes along the forest-rule merge path. It compares actual standalone bytes on validation vectors, with an error target of 0.10 relative to the centered validation norm in normalized coordinates. If no candidate qualifies, it keeps candidates within 10% of the lowest measured validation error and reports a warning.
- `--method cae` reuses the repository's adaptive chart autoencoder. It estimates a code width from local dimension and training variance, capped at 16 for automatic selection. `--latent` fixes the width in either mode. The original scripts retain their defaults.
- `--standardize` estimates a mean and standard deviation per column on the training split. This changes the feature geometry. Keep the original feature order and units for all subsequent inputs.
- The fitting pool uses at most 8,192 vectors by default. Configure `--sample-limit` and `--seed` if needed. Duplicate vectors stay in the same split. At least 12 distinct vectors are required. The internal split uses roughly 70% training, 15% validation and 15% test rows. Use separate files for independent subjects or later time periods.
- Use trusted ChartAE checkpoints only. Pass a compatible `.pt` file to `compress -m` or convert once with `python -m goodcover export atlas_cloud/results/torus6000/cloud.pt -o torus.gcm`. A model trained on one distribution may give very large errors on unrelated vectors of the same width.

## Set the error and storage policy

- By default the archive embeds decoder weights. The receiver needs the `.gcz` file, Python and NumPy. `--external` omits the decoder for shared-model workflows. Supply the matching `-m` argument when decoding. External CAE decoding retains full-precision model weights, while embedded CAE weights normally use half precision.
- `--bits` sets the precision per latent coordinate, from 2 to 16 bits, default 10. A larger value cannot recover information the model has already discarded.
- `--max-error` sets a maximum absolute error for each scalar in the original units. Additional quantized residuals cost space. The CLI verifies every decoded scalar including the final dtype cast before writing. Omitting this flag leaves errors unbounded. For very tight bounds, recheck at the destination to account for numerical library differences.
- `--route auto` uses the lowest normalized reconstruction error across charts, with up to four damped Gauss–Newton steps for a CAE of width up to 16. Use `gate` for the original CAE router, `best` for chart search alone, or `refine` for additional latent optimization up to 64 dimensions. Selection during coding can choose any trained chart. The topological audit concerns the training atlas.
- `--require-smaller` rejects an archive that fails to shrink both the source file and numerical array. `--skip-npz` skips measuring lossless NPZ. The default decoded output limit is 1 GiB. Increase `--max-mib` only with enough memory for the archive, output and temporaries.

Supported input is a dense, finite, real NPY array with 1 to 32 axes or a UTF-8 numeric CSV matrix. Float16, float32 and float64 keep their precision. Integers of magnitude up to 2⁵³ and CSV numbers decode to float64. Use `--header` for named CSV columns. Column order is checked when both the model and input carry names. CSV output is for matrices. The archive may contain column names and learned weights.

## Read the report

The compression ratio divides raw array bytes by actual archive bytes. A ratio below one means expansion. The report includes the source file comparison, a float32 baseline, first-use costs including an external model, and a measured lossless NPZ size. Check RMSE, maximum absolute error and relative L2 error. Mean cosine excludes pairs containing a zero vector. A relative error above 10% triggers a warning. This threshold is an advisory.

In the [repeated measurements](../benchmarks/measurements.csv), default CAE compression on correlated synthetic 128-dimensional features averaged 20.22× with 1.71% relative L2 error and 99.23% top-10 overlap. With a 0.01 absolute bound, it averaged 9.15×. Independent Gaussian vectors had 93.61% relative error without correction. For integer-valued handwritten digits, lossless NPZ was smaller than either default learned archive. Validate your own data before use.

On the 128-dimensional hidden activations of a digit classifier, the mean CAE ratio was 3.77×. Predictions agreed with uncompressed inputs in 99.70% of comparisons. A 0.01 bound gave 2.48× and 99.93% agreement. Predictions still changed in two of 2,695 comparisons across five overlapping splits. [Classifier measurements](../benchmarks/classification_summary.csv) include single PCA and direct scalar baselines.

To compare actual byte counts and reconstruction quality before choosing a setting, run this command from the source tree on a separate validation file. Set the tolerances in your own units. The command also measures unbounded coding and lossless NPZ.

~~~sh
python -m examples.compare_settings validation.npy -m model.gcm --max-error 0.01 0.001 --out settings.csv
~~~

## Python

~~~python
import numpy as np
from goodcover import Model, fit, encode_checked, decompress

train = np.load("demo_run/train.npy", allow_pickle=False)
x = np.load("demo_run/features.npy", allow_pickle=False)
model, report = fit(train, method="linear")
model = Model.from_bytes(model.to_bytes())
blob, scores = encode_checked(x, model, max_error=0.01)
y = decompress(blob)
assert x.shape == y.shape and scores["max_abs"] <= 0.01
~~~

Use `encode_checked` or `compress_file` for full round-trip verification. The lower-level `compress` function returns bytes only. Run `python -m unittest discover -v` from the repository root with the CAE dependencies installed.
