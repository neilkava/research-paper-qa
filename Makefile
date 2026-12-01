.PHONY: help install db up down test lint ingest-seed ingest ask eval-build eval push setup deploy

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:  ## local venv install (CPU torch)
	python3 -m venv .venv && . .venv/bin/activate && \
	pip install torch --index-url https://download.pytorch.org/whl/cpu && \
	pip install -e ".[eval,dev]"

db:  ## start only Postgres+pgvector (for running the app from your venv)
	docker compose up -d db

up:  ## build and run db + api at http://localhost:8000
	docker compose up --build -d && docker compose logs -f api

down:
	docker compose down

test:  ## run the test suite (needs Postgres: make db; creates DB rag_test)
	docker compose exec -T db psql -U rag -tc "SELECT 1 FROM pg_database WHERE datname='rag_test'" | grep -q 1 || \
	  docker compose exec -T db psql -U rag -c "CREATE DATABASE rag_test"
	pytest -q

lint:
	ruff check src tests

ingest-seed:  ## index the ~110 curated papers in data/seed_ids.txt (~15-25 min)
	arxiv-rag ingest --ids-file data/seed_ids.txt

ingest:  ## make ingest Q='cat:cs.IR AND abs:"dense retrieval"' N=50
	arxiv-rag ingest --query '$(Q)' --max-results $(or $(N),50)

ask:  ## make ask Q="How does ColBERT score passages?"
	arxiv-rag ask "$(Q)"

eval-build:  ## generate 100 synthetic questions from indexed chunks
	arxiv-rag eval-build -n $(or $(N),100)

eval:  ## recall@k for all retrieval modes + RAGAS faithfulness
	arxiv-rag eval

push:  ## build + push image to ECR
	./scripts/aws/push_image.sh

setup:  ## provision ECR, S3, IAM, SSM, EC2
	./scripts/aws/setup.sh

deploy:  ## push a new image and restart the EC2 stack
	./scripts/aws/deploy.sh
