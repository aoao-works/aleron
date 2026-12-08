# Calling Python (text, images, other file formats, metrics)

For what Aileron lacks (text, images, other file formats, metrics), call Python with a typed signature:
```aileron
extern "text.py" {        // relative to this file; `aileron check` verifies each def exists and takes these arguments
  fn encode(path: Str, n: Int) -> Result[(Tensor[i64, ?R, n], Tensor[i64, ?R]), Str] uses {fs}
}
```
- Parameter and return types and `uses` are required (`uses {}`: computes only). Types: `Int Float Bool Str`, tensors (Python gets a numpy copy; returns a numpy array or list), tuples; the return may be `Result[T, Str]` (a Python exception becomes `err("ValueError: ...")`; without `Result` it stops the program).
- Every returned value is checked against the declared type at the call (rank, sizes, dtype kind; float64 → f32 is converted, float → i64 is an error), so the code after it can rely on its type.
- No gradients pass through Python: keep the model in Aileron, use Python for data and evaluation.
- A Python function declared `-> Result[T, Str]` returns a plain T (Aileron wraps it in `ok`); raising makes the `err`.
- Python runs in the folder where `aileron run` was started (the data folder): open data files by their plain names.
- Python keeps no state between calls you can rely on: recompute (e.g. rebuild a vocabulary from train data in each call), or pass values as arguments.
- Data-flow checks see an extern call as a whole: if any argument is a test path, every result is test data. Load training and test data with separate calls (`encode("train.tsv")`, `encode_test("train.tsv", "test.tsv")` returning only test tensors).
