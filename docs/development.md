[Back to the README](../README.md)

# Development

```bash
# Fast tests: pure Python, no FSL/ANTs needed (what CI runs on Python 3.12-3.14)
pip install -r requirements-dev.txt
python -m pytest -m "not neuro"

# The full pipeline on one demo scan at 2 mm, inside the image (what CI's Docker job runs)
docker build --target test -t nipype-preprocess-on-brain-mr:test .
docker run --rm --memory 8g -v "$PWD/data:/data:ro" nipype-preprocess-on-brain-mr:test python -m pytest -m neuro /tests
```

The enhancement and K-means code is tested against a verbatim copy of the 2024 implementation, so the
refactor cannot quietly change the original outputs. Synthetic "phantom" brains with known tissue labels
(`tests/phantom.py`) cover the rest without any real data.
