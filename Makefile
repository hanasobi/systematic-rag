.PHONY: help install test lint format validate clean setup-kb validate-kb run-chunking \
       docker-login docker-build docker-push docker-deploy \
       argo-apply argo-embed argo-index argo-eval argo-rerank-eval argo-synthesis-eval \
       argo-llm-eval \
       k8s-deploy-vectordb k8s-teardown-vectordb \
       k8s-deploy-vllm-small k8s-deploy-vllm-mid k8s-deploy-vllm-large \
       k8s-teardown-vllm k8s-vllm-ready \
       llm-comparison-report \
       end-to-end-report naive-baseline-index naive-baseline-synthesis-eval

help:
	@echo "Available commands:"
	@echo "  make install   - Install package in development mode"
	@echo "  make test      - Run tests with coverage"
	@echo "  make lint      - Run code linting"
	@echo "  make format    - Format code with black"
	@echo "  make validate  - Run all validation steps (lint + test)"
	@echo "  make clean     - Clean generated files"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build  - Build Docker image for EKS"
	@echo "  make docker-push   - Push image to ECR"
	@echo "  make docker-deploy - Build + push in one step"
	@echo ""
	@echo "Argo Workflows:"
	@echo "  make argo-apply    - Apply WorkflowTemplates to EKS"
	@echo "  make argo-embed    - Submit embedding workflow (set MODEL, MODEL_TYPE, CHUNKS_PATH)"
	@echo "  make argo-index    - Submit indexing workflow (set CHUNKING_CONFIG, MODEL_NAME)"
	@echo "  make argo-eval     - Submit evaluation workflow (set INDEX_CONFIG, MODEL, MODEL_TYPE)"
	@echo "  make argo-rerank-eval - Submit GPU reranking eval (set RERANK_MODEL, RERANK_MODEL_TYPE)"
	@echo "  make argo-synthesis-eval - Submit synthesis eval (set RESPONSE_MODE, TEMPERATURE, PROMPT_VARIANT)"
	@echo "  make argo-llm-eval      - Submit LLM shootout eval (set LLM_PROVIDER, LLM_MODEL, VLLM_ENDPOINT)"
	@echo ""
	@echo "K8s VectorDB:"
	@echo "  make k8s-deploy-vectordb   - Deploy vectordb StatefulSet (set VECTORDB_TYPE)"
	@echo "  make k8s-teardown-vectordb - Teardown vectordb StatefulSet (set VECTORDB_TYPE)"
	@echo ""
	@echo "K8s vLLM (Phase 7):"
	@echo "  make k8s-deploy-vllm-small  - Deploy vLLM for 8B/14B (set VLLM_MODEL)"
	@echo "  make k8s-deploy-vllm-mid    - Deploy vLLM for 27B/32B (set VLLM_MODEL)"
	@echo "  make k8s-deploy-vllm-large  - Deploy vLLM for 70B (set VLLM_MODEL)"
	@echo "  make k8s-teardown-vllm      - Delete vLLM deployment"
	@echo "  make k8s-vllm-ready         - Wait for vLLM to be ready"
	@echo "  make llm-comparison-report  - Generate LLM comparison report"
	@echo ""
	@echo "Phase 8 (End-to-End):"
	@echo "  make naive-baseline-index          - Index naive baseline into local Qdrant"
	@echo "  make naive-baseline-synthesis-eval  - Run synthesis eval on naive baseline"
	@echo "  make end-to-end-report             - Generate Phase 8 End-to-End report"

install:
	pip install -e ".[dev]"

test:
	pytest tests/ -v --cov=src/rag_experiments --cov-report=term-missing --cov-report=html

lint:
	@echo "Running flake8..."
	flake8 src/rag_experiments tests --max-line-length=100 --extend-ignore=E203,W503
	@echo "Running mypy..."
	mypy src/rag_experiments --ignore-missing-imports

format:
	black src/rag_experiments tests scripts --line-length=100

validate: lint test
	@echo "All validation steps passed!"

setup-kb:
	python scripts/setup_knowledge_base.py

validate-kb:
	python scripts/validate_knowledge_base.py

run-chunking:
	python scripts/pipeline/run_chunking.py --matrix experiments/chunking_matrix.yaml --workers 5

# --- Docker / ECR ---
ECR_REGISTRY = YOUR_ACCOUNT.dkr.ecr.YOUR_REGION.amazonaws.com
ECR_REPO = rag-experiments
AWS_REGION = eu-central-1
IMAGE_TAG = dev
FULL_IMAGE = $(ECR_REGISTRY)/$(ECR_REPO):$(IMAGE_TAG)

docker-login:
	aws ecr get-login-password --region $(AWS_REGION) | \
		docker login --username AWS --password-stdin $(ECR_REGISTRY)

docker-build:
	docker build -t $(ECR_REPO):$(IMAGE_TAG) .
	docker tag $(ECR_REPO):$(IMAGE_TAG) $(FULL_IMAGE)

docker-push: docker-login
	docker push $(FULL_IMAGE)

docker-deploy: docker-build docker-push

# --- Argo Workflows ---
ARGO_NAMESPACE = ml-models
CHUNKING_CONFIG ?= recursive_1024_100
MODEL ?= intfloat/e5-large-v2
MODEL_TYPE ?= e5
MODEL_NAME ?= e5-large-v2
CHUNKS_PATH ?= data/processed/chunks/$(CHUNKING_CONFIG)
BATCH_SIZE ?= 256
S3_BUCKET ?= my-rag-experiments

argo-apply:
	kubectl apply -f workflows/ -n $(ARGO_NAMESPACE)

argo-embed:
	argo submit --from workflowtemplate/embedding-pipeline \
		-n $(ARGO_NAMESPACE) \
		-p model=$(MODEL) \
		-p model_type=$(MODEL_TYPE) \
		-p chunking_config=$(CHUNKING_CONFIG) \
		-p chunks_path=$(CHUNKS_PATH) \
		-p batch_size=$(BATCH_SIZE) \
		-p s3_bucket=$(S3_BUCKET)

EMBEDDINGS_PATH ?= data/processed/embeddings/$(CHUNKING_CONFIG)/$(MODEL_NAME)
INDEX_BATCH_SIZE ?= 500

# Vector database parameters (frozen baseline: qdrant server)
VECTORDB_TYPE ?= qdrant
VECTORDB_HOST ?= qdrant.ml-models.svc.cluster.local
VECTORDB_PORT ?= 6333
HNSW_EF ?=
HNSW_M ?=

# Search strategy parameters (Phase 4)
SEARCH_MODE ?= dense
ALPHA ?= 0.5
FORCE ?= false

# Reranking parameters (Phase 5)
RERANK_MODEL ?=
RERANK_MODEL_TYPE ?= cross_encoder
RETRIEVE_K ?= 100

argo-index:
	argo submit --from workflowtemplate/indexing-pipeline \
		-n $(ARGO_NAMESPACE) \
		-p chunking_config=$(CHUNKING_CONFIG) \
		-p model_name=$(MODEL_NAME) \
		-p chunks_path=$(CHUNKS_PATH) \
		-p embeddings_path=$(EMBEDDINGS_PATH) \
		-p batch_size=$(INDEX_BATCH_SIZE) \
		-p s3_bucket=$(S3_BUCKET) \
		-p force=$(FORCE) \
		-p vectordb_type=$(VECTORDB_TYPE) \
		-p vectordb_host="$(VECTORDB_HOST)" \
		-p vectordb_port="$(VECTORDB_PORT)" \
		-p hnsw_ef_construction="$(HNSW_EF)" \
		-p hnsw_m="$(HNSW_M)" \
		-p search_mode=$(SEARCH_MODE)

INDEX_CONFIG ?= recursive_1024_100__e5-large-v2
K_VALUES ?= 5 10 20
MLFLOW_EXPERIMENT ?=

argo-eval:
	argo submit --from workflowtemplate/eval-pipeline \
		-n $(ARGO_NAMESPACE) \
		-p index_config=$(INDEX_CONFIG) \
		-p model=$(MODEL) \
		-p model_type=$(MODEL_TYPE) \
		-p k_values="$(K_VALUES)" \
		-p s3_bucket=$(S3_BUCKET) \
		-p mlflow_experiment="$(MLFLOW_EXPERIMENT)" \
		-p vectordb_type=$(VECTORDB_TYPE) \
		-p vectordb_host="$(VECTORDB_HOST)" \
		-p vectordb_port="$(VECTORDB_PORT)" \
		-p search_mode=$(SEARCH_MODE) \
		-p alpha=$(ALPHA)

argo-rerank-eval:
	argo submit --from workflowtemplate/rerank-eval-pipeline \
		-n $(ARGO_NAMESPACE) \
		-p index_config=$(INDEX_CONFIG) \
		-p model=$(MODEL) \
		-p model_type=$(MODEL_TYPE) \
		-p k_values="$(K_VALUES)" \
		-p s3_bucket=$(S3_BUCKET) \
		-p mlflow_experiment="$(MLFLOW_EXPERIMENT)" \
		-p vectordb_type=$(VECTORDB_TYPE) \
		-p vectordb_host="$(VECTORDB_HOST)" \
		-p vectordb_port="$(VECTORDB_PORT)" \
		-p rerank_model="$(RERANK_MODEL)" \
		-p rerank_model_type=$(RERANK_MODEL_TYPE) \
		-p retrieve_k=$(RETRIEVE_K)

# Synthesis evaluation parameters (Phase 6)
RESPONSE_MODE ?= tree_summarize
TEMPERATURE ?= 0.0
PROMPT_VARIANT ?= standard
LLM_PROVIDER ?= openai
LLM_MODEL ?= gpt-4o-mini
EVALUATOR_LLM_PROVIDER ?= anthropic
EVALUATOR_LLM_MODEL ?= claude-haiku-4-5
K ?= 5

argo-synthesis-eval:
	argo submit --from workflowtemplate/synthesis-eval-pipeline \
		-n $(ARGO_NAMESPACE) \
		-p index_config=$(INDEX_CONFIG) \
		-p model=$(MODEL) \
		-p model_type=$(MODEL_TYPE) \
		-p k="$(K)" \
		-p s3_bucket=$(S3_BUCKET) \
		-p mlflow_experiment="$(MLFLOW_EXPERIMENT)" \
		-p vectordb_type=$(VECTORDB_TYPE) \
		-p vectordb_host="$(VECTORDB_HOST)" \
		-p vectordb_port="$(VECTORDB_PORT)" \
		-p response_mode=$(RESPONSE_MODE) \
		-p temperature=$(TEMPERATURE) \
		-p prompt_variant=$(PROMPT_VARIANT) \
		-p llm_provider=$(LLM_PROVIDER) \
		-p llm_model=$(LLM_MODEL) \
		-p evaluator_llm_provider=$(EVALUATOR_LLM_PROVIDER) \
		-p evaluator_llm_model=$(EVALUATOR_LLM_MODEL)

# LLM Shootout parameters (Phase 7)
VLLM_MODEL ?=
VLLM_ENDPOINT ?= http://vllm-svc.ml-models.svc.cluster.local:8000/v1
GPU_HOURLY_RATE ?= 0.98

argo-llm-eval:
	argo submit --from workflowtemplate/llm-shootout-pipeline \
		-n $(ARGO_NAMESPACE) \
		-p index_config=$(INDEX_CONFIG) \
		-p model=$(MODEL) \
		-p model_type=$(MODEL_TYPE) \
		-p k="$(K)" \
		-p s3_bucket=$(S3_BUCKET) \
		-p mlflow_experiment="$(MLFLOW_EXPERIMENT)" \
		-p vectordb_type=$(VECTORDB_TYPE) \
		-p vectordb_host="$(VECTORDB_HOST)" \
		-p vectordb_port="$(VECTORDB_PORT)" \
		-p response_mode=$(RESPONSE_MODE) \
		-p temperature=$(TEMPERATURE) \
		-p prompt_variant=$(PROMPT_VARIANT) \
		-p llm_provider=$(LLM_PROVIDER) \
		-p llm_model=$(LLM_MODEL) \
		-p evaluator_llm_provider=$(EVALUATOR_LLM_PROVIDER) \
		-p evaluator_llm_model=$(EVALUATOR_LLM_MODEL) \
		-p vllm_endpoint="$(VLLM_ENDPOINT)" \
		-p gpu_hourly_rate=$(GPU_HOURLY_RATE) \
		-p enable_faithfulness=true

# --- K8s vLLM Deployments (Phase 7) ---
k8s-deploy-vllm-small:
	@test -n "$(VLLM_MODEL)" || (echo "ERROR: set VLLM_MODEL"; exit 1)
	sed 's|MODEL_PLACEHOLDER|$(VLLM_MODEL)|g' k8s/vllm/vllm-small.yaml | kubectl apply -f - -n $(ARGO_NAMESPACE)

k8s-deploy-vllm-mid:
	@test -n "$(VLLM_MODEL)" || (echo "ERROR: set VLLM_MODEL"; exit 1)
	sed 's|MODEL_PLACEHOLDER|$(VLLM_MODEL)|g' k8s/vllm/vllm-mid.yaml | kubectl apply -f - -n $(ARGO_NAMESPACE)

k8s-deploy-vllm-large:
	@test -n "$(VLLM_MODEL)" || (echo "ERROR: set VLLM_MODEL"; exit 1)
	sed 's|MODEL_PLACEHOLDER|$(VLLM_MODEL)|g' k8s/vllm/vllm-large.yaml | kubectl apply -f - -n $(ARGO_NAMESPACE)

k8s-teardown-vllm:
	kubectl delete deployment vllm -n $(ARGO_NAMESPACE) --ignore-not-found
	kubectl delete service vllm-svc -n $(ARGO_NAMESPACE) --ignore-not-found

k8s-vllm-ready:
	kubectl rollout status deployment/vllm -n $(ARGO_NAMESPACE) --timeout=300s

llm-comparison-report:
	python scripts/pipeline/run_llm_comparison.py \
		--results-dir data/evaluation/results \
		--output docs/PHASE7_LLM_SHOOTOUT.md

# --- K8s VectorDB StatefulSets ---
k8s-deploy-vectordb:
	kubectl apply -f k8s/vectordbs/$(VECTORDB_TYPE).yaml -n $(ARGO_NAMESPACE)
	@echo "Waiting for $(VECTORDB_TYPE) to be ready..."
	kubectl rollout status statefulset/$(VECTORDB_TYPE) -n $(ARGO_NAMESPACE) --timeout=120s

k8s-teardown-vectordb:
	kubectl delete -f k8s/vectordbs/$(VECTORDB_TYPE).yaml -n $(ARGO_NAMESPACE)

# --- Phase 8: End-to-End Evaluation ---
NAIVE_CHUNKING_CONFIG ?= fixed_256_25
NAIVE_MODEL_NAME ?= bge-base-en-v1.5
NAIVE_EMBEDDINGS_PATH ?= data/processed/embeddings/$(NAIVE_CHUNKING_CONFIG)/$(NAIVE_MODEL_NAME)

naive-baseline-index:
	python scripts/pipeline/run_indexing.py \
		--chunks data/processed/chunks/$(NAIVE_CHUNKING_CONFIG) \
		--embeddings $(NAIVE_EMBEDDINGS_PATH) \
		--chunking-config $(NAIVE_CHUNKING_CONFIG) \
		--model-name $(NAIVE_MODEL_NAME) \
		--vectordb-type qdrant --vectordb-host localhost --vectordb-port 6333

naive-baseline-synthesis-eval:
	python scripts/pipeline/run_synthesis_eval.py \
		--index data/processed/indexes/$(NAIVE_CHUNKING_CONFIG)__$(NAIVE_MODEL_NAME) \
		--model BAAI/$(NAIVE_MODEL_NAME) --model-type bge \
		--vectordb-type qdrant --vectordb-host localhost --vectordb-port 6333 \
		--response-mode tree_summarize --temperature 0.0 --prompt-variant standard \
		--llm-provider openai --llm-model gpt-4o-mini \
		--output data/evaluation/results/naive

end-to-end-report:
	python scripts/pipeline/run_end_to_end_report.py \
		--results-dir data/evaluation/results \
		--phase7-dir data/evaluation/results/phase7 \
		--output docs/PHASE8_END_TO_END.md

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache/
	rm -rf .coverage
	rm -rf htmlcov/
	rm -rf .mypy_cache/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
