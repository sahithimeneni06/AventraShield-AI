#Install libraries
!pip install -q pandas openpyxl xlrd pyarrow chardet

import os
import json
import pandas as pd
import numpy as np
from google.colab import files
import chardet
from datetime import datetime

SUPPORTED_EXTENSIONS = [
    ".csv",
    ".xlsx",
    ".xls",
    ".json"
]

MAX_FILE_SIZE_MB = 100

uploaded = files.upload()

filename = list(uploaded.keys())[0]

print(filename)

extension = os.path.splitext(filename)[1].lower()

if extension not in SUPPORTED_EXTENSIONS:
    raise Exception("Unsupported File Type")

print("Supported File")

file_size = os.path.getsize(filename)

size_mb = file_size/(1024*1024)

print(size_mb)
if size_mb > MAX_FILE_SIZE_MB:
    raise Exception("File too large")

print("Valid File Size")

if extension == ".csv":

    with open(filename,'rb') as f:

        result = chardet.detect(f.read())

    encoding = result['encoding']

    print(encoding)

