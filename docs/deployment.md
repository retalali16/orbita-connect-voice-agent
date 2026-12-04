# Deployment (Azure)

> **Check first – ACS telephony scope.** Microsoft Learn's Call Automation and Audio Streaming
> concept pages (updated 2026-09-23) carry a notice that, after an announced Product Terms
> update, "Call Automation, Call Recording, and Audio Streaming support only Microsoft Teams
> interoperability scenarios: Teams Meeting interop, Teams click-to-call, and Teams Phone
> extensibility (TPE)" (details: https://aka.ms/acs-retirement). Confirm the effective date and
> what it means for your PSTN numbers / Direct Routing before go-live. The application code is
> the same for TPE (incoming calls still arrive as `IncomingCall` and are answered with
> `answer_call`); only number provisioning and the transfer target type change.

## Prerequisites (existing resources)

* Azure Communication Services with a phone number (or Teams Phone extensibility) whose
  IncomingCall events will be routed to this service.
* Azure AI Speech; this deployment uses its key stored in Key Vault because the existing Speech
  resource does not have a custom domain for Entra ID auth.
* Azure OpenAI with a chat deployment and an **embedding** deployment (see `environment.md`).
* Azure AI Search (Basic tier or above for semantic ranker if you enable it).
* An Azure Container Registry the deployment identity can pull from.

## Steps

1. Copy `infra/bicep/main.parameters.staging.example.json` to a private working file
   (`infra/bicep/main.parameters.staging.json`) and fill in your resource names and image tag. The
   file references the existing SQL, Storage, Managed Redis, Service Bus, ACS, AI Search, and model
   resources in your resource group; it does not provision replacements.

2. Build the image in the existing ACR. Use the same tag in the parameter file.

```powershell
az acr build -r <registry> -t call-center-agent:<tag> .
```

3. Generate the webhook key and preview the deployment. Keep this PowerShell window open so the
   same key can be saved in Key Vault and reused in the second deployment pass.

```powershell
$eventGridWebhookKey = python -c "import secrets; print(secrets.token_urlsafe(48))"
az deployment group what-if --name callcenter-staging-infra -g <resource-group> `
  -f infra/bicep/main.bicep `
  -p '@infra/bicep/main.parameters.staging.json' `
  -p "eventGridWebhookKey=$eventGridWebhookKey" deployIncomingCallSubscription=false
```

Review the what-if output before deploying. SQL, Storage, Redis, Service Bus, and the ACS system
topic should be listed as existing resources, not replacements.

4. If the preview is correct, create the app hosting, identity, Key Vault, Blob containers, and
role assignments:

```powershell
az deployment group create --name callcenter-staging-infra -g <resource-group> `
  -f infra/bicep/main.bicep `
  -p '@infra/bicep/main.parameters.staging.json' `
  -p "eventGridWebhookKey=$eventGridWebhookKey" deployIncomingCallSubscription=false
```

5. Save the speech key, ACS connection string, URL signing key, phone hash pepper, PII encryption
key, admin API key, and the same webhook key as secrets in the new Key Vault. Secret names are in
`environment.md`. Do not put their values in source control.

6. In `<sql-database>`, create a database user for the app's managed identity and grant runtime
permissions. The schema migrations already ran; do not grant `db_ddladmin` to the runtime identity.

```sql
CREATE USER [callctr-staging-id] FROM EXTERNAL PROVIDER;
ALTER ROLE db_datareader ADD MEMBER [callctr-staging-id];
ALTER ROLE db_datawriter ADD MEMBER [callctr-staging-id];
```

7. Publish the post-call Function app from Bash (Git Bash or WSL) using the `functionAppName` output:

```bash
FUNCTION_APP=<functionAppName-output> scripts/build_functions.sh
```

8. Check `/health/ready`, then run the same deployment again with
`deployIncomingCallSubscription=true`; reuse the webhook key from step 3. The recording-ready
subscription created manually in the portal is left in place.

Uploading files to Blob Storage does not make them usable by the agent: documents become
searchable only through the ingestion API; ticket data becomes queryable only after SQL import.
Details: `data/seed/policies/README.md`, `data/seed/historical_tickets/README.md`.

## Runtime configuration

* Start command (in the image): `uvicorn app.main:app --host 0.0.0.0 --port 8000 --ws websockets
  --timeout-graceful-shutdown 30`. One process per container; scale with replicas.
* Probes: liveness `/health/live`, readiness `/health/ready` (fails when a live-call dependency is
  missing/unhealthy, embeddings verification failed, or the replica is at call capacity).
* Scaling: HTTP rule on concurrent requests = `callsPerReplica` (each call holds one WebSocket).
  Scale-in drains: readiness flips to not-ready, live calls get up to 25 s, then end gracefully.
* Recording: disabled by default (`recordingEnabled` Bicep parameter); enable only after the
  greeting contains an approved recording-consent notice. The existing Storage account is shared,
  so this deployment deliberately does not replace its account-wide lifecycle policy. Configure
  call-recordings retention in the Storage account after checking its current lifecycle rules.

## Environments

Deploy one resource group per environment (`environmentName` = dev/test/staging/prod).
`ENVIRONMENT` is derived from it; staging/production enforce the security guards listed in
`environment.md`.

## Local pre-deployment recording check

The app can run locally while using Azure SQL, Redis, Speech, Search, Blob Storage, and Service
Bus. The post-call Function must also run locally; otherwise ACS recording events stay in the
Azure `post-call` queue and no worker copies the recording into Blob Storage.

1. Sign in with the Entra user that has access to the Azure resources, then run:

```powershell
az login
python -m scripts.validate_environment --live
```

`/health/ready` is the stronger app check for SQL, Redis, Blob, embeddings, and analyzers. Run the
app with `python -m uvicorn app.main:app --port 8000 --ws websockets`, then in another PowerShell
window run `Invoke-RestMethod http://127.0.0.1:8000/health/ready`. Expect `status = ready`,
`sql/redis/blob = ok`, and no failed embedding or analyzer checks.

2. The Event Grid subscription for **Recording File Status Updated** sends completed
recordings to `<servicebus-namespace>/post-call`. A separate **Incoming Call** subscription is required for the
local app. Point its WebHook endpoint at
`<ACS_CALLBACK_BASE_URL>/api/events/incoming-call?key=<SECURITY_EVENTGRID_WEBHOOK_KEY>` while the
dev tunnel is online and forwarding port 8000.

3. Copy `functions/local.settings.azure.example.json` to `functions/local.settings.json`. For local
identity-based connections, the Functions host uses your developer login; don't add a managed
identity credential or secret to this file. Install Azure Functions Core Tools v4, then start the
local post-call worker from the project root:

```powershell
.\scripts\run_local_functions.ps1
```

The local developer account needs Azure Service Bus Data Receiver on the namespace, Azure Service
Bus Data Sender for the app's direct post-call fallback, and Storage Blob Data Contributor for the
recording container. Azure Functions host storage also needs Storage Blob Data Owner on `<storage-account>`.
The identity-based local connection pattern uses the developer's credential rather than a local
emulator or a Function App managed identity; see [Microsoft's Functions connection guidance](https://learn.microsoft.com/azure/azure-functions/manage-connections).

4. Make one short, consented test call. After hangup, verify all three signs:

* Function logs contain `recording stored` with a positive byte count.
* In Storage account `<storage-account>` → `call-recordings`, a WAV appears under
  `YYYY/MM/DD/<call-id>/recording-0.wav`.
* In SQL `<sql-database>`, `dbo.calls.recording_blob` is populated for that call.

If the Service Bus message stays active, the local Function isn't connected or lacks receiver
access. If it reaches the dead-letter queue, inspect Function logs and the `dead_letters` table.
