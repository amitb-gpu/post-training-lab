import os

# Tests run on CPU so they never touch a GPU that is busy training.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
