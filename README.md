# ARM Scientific Data Discovery Assistant

A domain-specific AI/ML application for discovering
Atmospheric Radiation Measurement scientific datasets.

## Objectives

- Harvest and normalize scientific metadata.
- Process NetCDF scientific data.
- Implement hybrid semantic and keyword retrieval.
- Build training and evaluation datasets.
- Develop grounded conversational AI.
- Integrate ARM scientific services.
- Evaluate and deploy a reliable AI platform.

## Current phase

Phase 1: Scientific metadata ingestion.

## Setup

conda create -n arm-discovery python=3.11 -y
conda activate arm-discovery
python -m pip install -e ".[dev]"
cp .env.example .env

## Run ingestion

python -m scripts.ingest_metadata --limit 100

## Inspect metadata

python -m scripts.inspect_metadata

## Offline demonstration

python -m scripts.ingest_fixture

## Run tests

pytest -v

## Code quality

ruff check app scripts tests
mypy app

## Data provenance

Original metadata records are preserved using
SHA-256 content-addressed storage.

Synthetic test data is stored separately from
public scientific metadata.

## Disclaimer

This is an independent educational project.
It is not an official ARM or ORNL application.
