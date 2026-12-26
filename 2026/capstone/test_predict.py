"""Send a test facade to the running service and check the answer.

    python test_predict.py                                   # http://localhost:9696
    python test_predict.py https://<your-modal-url>          # the cloud deployment
"""
import json
import sys
import urllib.request
import uuid
from pathlib import Path

url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9696").rstrip("/")
picture = Path(__file__).parent / "sample_facade.png"

boundary = uuid.uuid4().hex
body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{picture.name}\"\r\n"
        f"Content-Type: image/png\r\n\r\n").encode() + picture.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
request = urllib.request.Request(f"{url}/predict", data=body, method="POST",
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
with urllib.request.urlopen(request, timeout=120) as response:
    result = json.load(response)

assert {"summary", "counts", "grammar", "boxes"} <= set(result)
assert result["counts"].get("window", 0) > 10, result["counts"]
print(result["summary"])
print(json.dumps(result["counts"]))
