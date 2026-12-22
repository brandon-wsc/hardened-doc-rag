# Deploy to GCP (Cloud Run and Cloud SQL)

This runbook sets up automated continuous deployment to Google Cloud Platform via `.github/workflows/deploy.yml`.

## Stack overview

- **Cloud Run** runs the container built from `Dockerfile` on port `8000`. The workflow sets `--max-instances=1` and `--session-affinity` so in-memory `AccessGate` quota counters, login throttles, and Chainlit WebSocket sessions stay on one instance.
- **Cloud SQL for PostgreSQL 16** stores staged pages, indexed chunks, `tsvector` full-text indexes, and `pgvector 0.8.x` embeddings. Cloud Run connects over the Cloud SQL Unix socket via `--add-cloudsql-instances`.
- **Artifact Registry** stores immutable images tagged with the commit SHA and `latest`.
- **Secret Manager** injects runtime secrets (`DATABASE_URL`, `OPENAI_API_KEY`, `MAGIC_TOKEN`, `ACCESS_PASSWORD`, `SESSION_SECRET`, and `CHAINLIT_AUTH_SECRET`) into Cloud Run at startup.
- **Workload Identity Federation (WIF)** lets GitHub Actions authenticate to GCP without static service account JSON keys.

## One-time GCP bootstrap

Set your project values in a shell session before running the commands below. Replace the placeholder values with your project ID, region, repository, and database password.

```bash
export GCP_PROJECT_ID="your-gcp-project-id"
export GCP_REGION="us-central1"
export GCP_ARTIFACT_REPO="hardened-doc-rag"
export GCP_SERVICE_NAME="hardened-doc-rag"
export CLOUDSQL_INSTANCE_NAME="hardened-doc-rag-pg16"
export GCP_CLOUDSQL_INSTANCE="${GCP_PROJECT_ID}:${GCP_REGION}:${CLOUDSQL_INSTANCE_NAME}"
export DB_NAME="hardened_doc_rag"
export DB_USER="rag"
export DB_PASSWORD="replace-with-strong-password"
export GITHUB_REPO="brandon-wsc/hardened-doc-rag"
export GCP_PROJECT_NUMBER="$(gcloud projects describe "${GCP_PROJECT_ID}" --format='value(projectNumber)')"

gcloud config set project "${GCP_PROJECT_ID}"
```

### 1. Enable required APIs

```bash
gcloud services enable \
  run.googleapis.com \
  sqladmin.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  iam.googleapis.com \
  iamcredentials.googleapis.com \
  cloudresourcemanager.googleapis.com
```

### 2. Create the Artifact Registry repository

```bash
gcloud artifacts repositories create "${GCP_ARTIFACT_REPO}" \
  --repository-format=docker \
  --location="${GCP_REGION}" \
  --description="Container images for hardened-doc-rag"
```

### 3. Create the Cloud SQL PostgreSQL 16 instance

Use `db-custom-1-3840` (1 vCPU, 3.75 GB RAM) or larger so the 371 MB `halfvec(1536)` HNSW index fits in memory alongside shared buffers.

```bash
gcloud sql instances create "${CLOUDSQL_INSTANCE_NAME}" \
  --database-version=POSTGRES_16 \
  --region="${GCP_REGION}" \
  --tier=db-custom-1-3840 \
  --storage-type=SSD \
  --storage-size=20GB \
  --storage-auto-increase

gcloud sql databases create "${DB_NAME}" \
  --instance="${CLOUDSQL_INSTANCE_NAME}"

gcloud sql users create "${DB_USER}" \
  --instance="${CLOUDSQL_INSTANCE_NAME}" \
  --password="${DB_PASSWORD}"
```

Connect to the database and enable `pgvector`:

```bash
gcloud sql connect "${CLOUDSQL_INSTANCE_NAME}" --user=postgres --database="${DB_NAME}"
```

Run this SQL statement inside `psql`, then exit:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

### 4. Create Secret Manager secrets

Create all six secrets expected by `.github/workflows/deploy.yml`. The Cloud SQL Unix socket URL format omits the TCP host and passes `host=/cloudsql/<PROJECT>:<REGION>:<INSTANCE>` as a query parameter.

```bash
printf '%s' "postgresql://${DB_USER}:${DB_PASSWORD}@/${DB_NAME}?host=/cloudsql/${GCP_CLOUDSQL_INSTANCE}" \
  | gcloud secrets create hardened-doc-rag-database-url --data-file=-

printf '%s' "replace-with-openrouter-or-openai-key" \
  | gcloud secrets create hardened-doc-rag-openai-api-key --data-file=-

printf '%s' "replace-with-magic-token" \
  | gcloud secrets create hardened-doc-rag-magic-token --data-file=-

printf '%s' "replace-with-access-password" \
  | gcloud secrets create hardened-doc-rag-access-password --data-file=-

printf '%s' "replace-with-session-secret" \
  | gcloud secrets create hardened-doc-rag-session-secret --data-file=-

printf '%s' "replace-with-chainlit-auth-secret" \
  | gcloud secrets create hardened-doc-rag-chainlit-auth-secret --data-file=-
```

Grant the default Cloud Run runtime service account access to Secret Manager and Cloud SQL:

```bash
export RUNTIME_SA="${GCP_PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

gcloud projects add-iam-policy-binding "${GCP_PROJECT_ID}" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/secretmanager.secretAccessor"

gcloud projects add-iam-policy-binding "${GCP_PROJECT_ID}" \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/cloudsql.client"
```

### 5. Configure Workload Identity Federation and the deploy service account

Create a dedicated deploy service account and grant only the roles needed to push images and deploy Cloud Run revisions:

```bash
export DEPLOY_SA_NAME="github-deployer"
export GCP_DEPLOY_SA="${DEPLOY_SA_NAME}@${GCP_PROJECT_ID}.iam.gserviceaccount.com"

gcloud iam service-accounts create "${DEPLOY_SA_NAME}" \
  --display-name="GitHub Actions Cloud Run deployer"

gcloud projects add-iam-policy-binding "${GCP_PROJECT_ID}" \
  --member="serviceAccount:${GCP_DEPLOY_SA}" \
  --role="roles/run.admin"

gcloud projects add-iam-policy-binding "${GCP_PROJECT_ID}" \
  --member="serviceAccount:${GCP_DEPLOY_SA}" \
  --role="roles/artifactregistry.writer"

gcloud iam service-accounts add-iam-policy-binding "${RUNTIME_SA}" \
  --member="serviceAccount:${GCP_DEPLOY_SA}" \
  --role="roles/iam.serviceAccountUser"
```

Create the WIF pool and OIDC provider restricted to this GitHub repository:

```bash
gcloud iam workload-identity-pools create "github-pool" \
  --location="global" \
  --display-name="GitHub Actions Pool"

gcloud iam workload-identity-pools providers create-oidc "github-provider" \
  --location="global" \
  --workload-identity-pool="github-pool" \
  --display-name="GitHub Actions OIDC Provider" \
  --issuer-uri="https://token.actions.githubusercontent.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.actor=assertion.actor,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition="assertion.repository == '${GITHUB_REPO}' && (assertion.ref == 'refs/heads/main' || assertion.ref.startsWith('refs/heads/release/'))"

gcloud iam service-accounts add-iam-policy-binding "${GCP_DEPLOY_SA}" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${GCP_PROJECT_NUMBER}/locations/global/workloadIdentityPools/github-pool/attribute.repository/${GITHUB_REPO}"
```

Print the full WIF provider resource name for GitHub Actions:

```bash
gcloud iam workload-identity-pools providers describe "github-provider" \
  --location="global" \
  --workload-identity-pool="github-pool" \
  --format="value(name)"
```

### 6. Configure GitHub Actions variables and environment

In GitHub, open **Settings > Environments** and create an environment named `production`.

Then open **Settings > Secrets and variables > Actions > Variables** and add the repository variables read by `.github/workflows/deploy.yml`:

| Variable | Required | Default | Example value |
|----------|----------|---------|---------------|
| `GCP_PROJECT_ID` | Yes | None | `my-gcp-project` |
| `GCP_REGION` | Yes | None | `us-central1` |
| `GCP_ARTIFACT_REPO` | Yes | None | `hardened-doc-rag` |
| `GCP_CLOUDSQL_INSTANCE` | Yes | None | `my-gcp-project:us-central1:hardened-doc-rag-pg16` |
| `GCP_WIF_PROVIDER` | Yes | None | `projects/123456789/locations/global/workloadIdentityPools/github-pool/providers/github-provider` |
| `GCP_DEPLOY_SA` | Yes | None | `github-deployer@my-gcp-project.iam.gserviceaccount.com` |
| `GCP_SERVICE_NAME` | No | `hardened-doc-rag` | `hardened-doc-rag` |
| `GCP_MIN_INSTANCES` | No | `0` | `0` |
| `GCP_CPU` | No | `1` | `1` |
| `GCP_MEMORY` | No | `1Gi` | `1Gi` |

## Migrate the local database to Cloud SQL

Export the local Docker PostgreSQL database in custom format, open a tunnel with Cloud SQL Auth Proxy, and restore into Cloud SQL.

1. Dump the local database:

```bash
pg_dump \
  --format=custom \
  --no-owner \
  --no-privileges \
  --file=hardened_doc_rag.dump \
  "postgresql://rag:rag_dev_password@localhost:5432/hardened_doc_rag"
```

2. Start Cloud SQL Auth Proxy on local port `5433` in a separate terminal:

```bash
cloud-sql-proxy "${GCP_CLOUDSQL_INSTANCE}" --port=5433
```

3. Restore the dump into Cloud SQL:

```bash
pg_restore \
  --no-owner \
  --no-privileges \
  --clean \
  --if-exists \
  --dbname="postgresql://${DB_USER}:${DB_PASSWORD}@127.0.0.1:5433/${DB_NAME}" \
  hardened_doc_rag.dump
```

4. If you restored without the vector index or want a fresh HNSW graph, rebuild the index over the proxy:

```bash
DATABASE_URL="postgresql://${DB_USER}:${DB_PASSWORD}@127.0.0.1:5433/${DB_NAME}" \
  uv run hardened-rag rebuild-index
```

## Trigger a deployment

Pushing any `release/**` branch runs `.github/workflows/deploy.yml`:

```bash
git checkout -b release/v0.1
git push -u origin release/v0.1
```

The workflow runs the `quality_gate` job (`ruff`, `basedpyright`, `scripts/check-boundaries.py`, and unit tests), builds and pushes the `linux/amd64` container image tagged with `${GITHUB_SHA}` and `latest`, deploys the revision to Cloud Run, and checks `GET /login` (Cloud Run's Google Frontend reserves `/healthz`).

To redeploy `main` or an existing `release/**` branch without pushing a new commit, open **Actions > Deploy to GCP Cloud Run** in GitHub and select **Run workflow** (`workflow_dispatch`). The WIF provider condition restricts OIDC deployment tokens to `main` and `release/**`.

## Pause and resume Cloud SQL (optional cost control)

Cloud Run scales to zero automatically when `GCP_MIN_INSTANCES=0`. Cloud SQL stays billed while running, so pause the instance between demos and resume it when needed:

```bash
# Pause (storage only)
gcloud sql instances patch "${CLOUDSQL_INSTANCE_NAME}" --activation-policy=NEVER

# Resume
gcloud sql instances patch "${CLOUDSQL_INSTANCE_NAME}" --activation-policy=ALWAYS
```

## Optional query-time VLM PDF mounting

Query-time visual page inspection is optional. When `PDF_SOURCE_DIR` is unset, Cloud Run answers from indexed Markdown chunks and tables in PostgreSQL without local PDF files.

To enable query-time VLM inspection on Cloud Run, upload your source PDFs to a Cloud Storage bucket, mount that bucket into Cloud Run as a GCS FUSE volume (for example at `/mnt/pdfs`), and set `PDF_SOURCE_DIR=/mnt/pdfs` on the service.
