# Task: edit — modify an existing CNN program

You are given a working program (copy it from the starter path given to you into your solution file first).
It trains a CNN on synthetic 1×28×28 images with 10 classes and prints `acc=...`.

Change it so that:
1. Input images are 3×32×32 instead of 1×28×28 (data generation and the teacher must follow:
   the teacher matrix maps the flattened image to the 10 classes).
2. A second block is inserted after the first pooling: Conv2d(8→16, kernel 5, padding 0) → ReLU → MaxPool(2).
3. Everything else (training loop, optimizer, steps, output format) stays the same.

Pass: the program runs and the final `acc=` value is ≥ 0.9.
