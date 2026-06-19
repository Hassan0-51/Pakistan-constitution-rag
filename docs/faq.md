# FAQ

## Why does the API need a `.env` file?
The app reads API keys and model settings from environment variables.

## Do I need to rerun the pipeline after code changes?
Only if you changed the chunking logic or the source data.

## Can I run the frontend separately?
The frontend is served by the FastAPI app, so the recommended flow is to run the API and open the UI through the backend.
