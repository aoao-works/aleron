# Task: textcls — teacher/student text classifier

1. Data: token ids `X` = 256×12 integers drawn uniformly from [0, 50).
2. Architecture `TextNet`: Embedding(vocab 50 → 16) → LayerNorm(16)
   → mean over the sequence dimension → Linear(16→3).
3. Teacher = a `TextNet` initialized with one seed; student = a `TextNet` initialized with a
   different seed. Labels = argmax of the teacher's output (do not train the teacher).
4. Train the student full-batch for 300 steps with Adam (lr 0.02) on cross-entropy loss.
5. Print, as the last line of output, `acc=<student training accuracy>`.

Pass: the `acc=` value is ≥ 0.9.
