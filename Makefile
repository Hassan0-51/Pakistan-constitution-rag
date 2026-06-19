PYTHON ?= python

run:
	$(PYTHON) -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

setup:
	$(PYTHON) -m pip install -r requirements.txt

check:
	$(PYTHON) -m scripts.check_environment

extract:
	$(PYTHON) -m scripts.extract_pdf

chunk:
	$(PYTHON) -m scripts.chunk_document

build:
	$(PYTHON) -m scripts.build_vectorstore
