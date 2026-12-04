// AI voice call center – Azure infrastructure.
//
// Creates hosting, app identity, Key Vault, Blob containers, custom Event Grid topic,
// role assignments, and monitoring/alerts.
// Uses EXISTING: Storage, Azure Managed Redis, Azure SQL, Service Bus, ACS system topic,
// Communication Services, Speech, Azure OpenAI, and AI Search. No model deployments are created.
//
// Deploy in two passes (Event Grid validates the webhook, so the app must be running first):
//   az deployment group create -g <rg> -f main.bicep -p main.parameters.json -p deployIncomingCallSubscription=false
//   (push image, wait for /health/ready) then re-run with deployIncomingCallSubscription=true

targetScope = 'resourceGroup'

@description('Short prefix for resource names (3-11 lowercase letters/digits).')
@minLength(3)
@maxLength(11)
param prefix string
param location string = resourceGroup().location
@allowed(['dev', 'test', 'staging', 'prod'])
param environmentName string = 'prod'

@description('Orchestrator container image, e.g. <registry>.azurecr.io/call-center-agent:1.0.0')
param containerImage string
@description('Registry server for the image (pulled with the managed identity).')
param containerRegistryServer string
@description('Name of the Azure Container Registry in THIS resource group (AcrPull is granted to the managed identity). Leave empty if the registry lives elsewhere and grant AcrPull manually.')
param containerRegistryName string = ''

@description('Existing Azure Communication Services resource name.')
param acsName string
@description('Existing Azure AI Speech resource name (Speech key is read from Key Vault).')
param speechName string
@description('Azure region of the Speech resource, used with its Speech key.')
param speechRegion string = 'eastus'
@description('Existing Azure OpenAI resource name (chat deployment).')
param openAiName string
@description('Existing Azure OpenAI resource hosting the EMBEDDING deployment (may equal openAiName).')
param embeddingOpenAiName string = openAiName
@description('Existing Azure AI Search service name.')
param searchName string

@description('Existing Storage account used for recordings and function state.')
param storageAccountName string
@description('Existing Azure Managed Redis resource name.')
param redisName string
@description('Managed Redis endpoint host without port, e.g. <redis-name>.<region>.redis.azure.net.')
param redisHostName string
@description('Existing Azure SQL logical server name.')
param sqlServerName string
@description('Existing Azure SQL database name.')
param sqlDatabaseName string
@description('Existing Service Bus namespace name.')
param serviceBusNamespaceName string
@description('Existing ACS Event Grid system topic name.')
param acsSystemTopicName string
@description('Entra object id of the operator who will upload secrets into this deployment Key Vault.')
param keyVaultSecretsOfficerObjectId string

param chatDeployment string
param embeddingDeployment string
param embeddingModel string
@description('Vector size returned by the embedding deployment (e.g. 3072 for text-embedding-3-large).')
param embeddingDimensions int

@description('E.164 number / Teams app id of the human-agent queue.')
param transferTarget string = ''
@allowed(['phone', 'acs_user', 'teams_app'])
param transferTargetType string = 'phone'

@secure()
@description('Secret appended as ?key= to the IncomingCall webhook URL.')
param eventGridWebhookKey string
param deployIncomingCallSubscription bool = false
param minReplicas int = 2
param maxReplicas int = 20
@description('Concurrent calls per replica (each call holds one WebSocket = one concurrent request).')
param callsPerReplica int = 40
@description('Enable call recording only after the greeting contains a suitable recording consent notice.')
param recordingEnabled bool = false
@description('Existing queue receiving ACS recording-ready events.')
param postCallQueueName string = 'post-call'
param alertEmail string = ''

var suffix = uniqueString(resourceGroup().id, prefix)
var name = '${prefix}-${environmentName}'
var tags = { app: 'call-center-agent', environment: environmentName }
var containers = ['call-recordings', 'transcripts', 'call-summaries', 'conversation-events', 'customer-attachments', 'knowledge-documents', 'eventgrid-deadletter', 'seed-data']

// Built-in role definition ids
var roles = {
  blobDataContributor: 'ba92f5b4-2d11-453d-a403-e96b0029c9fe'
  blobDataOwner: 'b7e6dc6d-f1e8-4753-8033-0f276bb0955b'
  queueDataContributor: '974c5e8b-45b9-4653-ba55-5f855dd0fb88'
  serviceBusSender: '69a216fc-b8fb-44d8-bc22-1f3c2cd27a39'
  serviceBusReceiver: '4f6d3b9b-027b-4f4c-9142-0e5a2a2247e0'
  eventGridSender: 'd5a91429-5739-47e2-a06b-3470a27159e7'
  keyVaultSecretsUser: '4633458b-17de-408a-b874-0445c86b69e6'
  keyVaultSecretsOfficer: 'b86a8fe4-44ce-4948-aee5-eccb2c155cd7'
  cognitiveServicesUser: 'a97b65f3-24c7-4388-baec-2e87135dc908'
  openAiUser: '5e0bd9bd-7b93-4f28-af87-19fc36ad61bd'
  searchIndexDataContributor: '8ebe5a00-799e-43f5-93ac-243d3dce84a7'
  searchServiceContributor: '7ca78c08-252a-4471-8644-bb5ff32d4ba0'
  acrPull: '7f951dda-4ed3-4680-a7ca-43fe172d538d'
}

// ------------------------------------------------------------------ existing AI + ACS resources
resource acs 'Microsoft.Communication/communicationServices@2023-04-01' existing = { name: acsName }
resource speech 'Microsoft.CognitiveServices/accounts@2023-05-01' existing = { name: speechName }
resource openAi 'Microsoft.CognitiveServices/accounts@2023-05-01' existing = { name: openAiName }
resource embeddingOpenAi 'Microsoft.CognitiveServices/accounts@2023-05-01' existing = { name: embeddingOpenAiName }
resource search 'Microsoft.Search/searchServices@2023-11-01' existing = { name: searchName }

// ------------------------------------------------------------------ identity + observability
resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${name}-id'
  location: location
  tags: tags
}

resource logs 'Microsoft.OperationalInsights/workspaces@2022-10-01' = {
  name: '${name}-logs'
  location: location
  tags: tags
  properties: { sku: { name: 'PerGB2018' }, retentionInDays: 30 }
}

resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: '${name}-ai'
  location: location
  kind: 'web'
  tags: tags
  properties: { Application_Type: 'web', WorkspaceResourceId: logs.id, DisableLocalAuth: false }
}

// ------------------------------------------------------------------ Key Vault
resource vault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: 'kv${prefix}${take(suffix, 8)}'
  location: location
  tags: tags
  properties: {
    tenantId: subscription().tenantId
    sku: { family: 'A', name: 'standard' }
    enableRbacAuthorization: true
    enableSoftDelete: true
    enablePurgeProtection: true
    publicNetworkAccess: 'Enabled'
  }
}

// ------------------------------------------------------------------ Existing Storage (artifacts)
resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' existing = {
  name: storageAccountName
}

resource blobService 'Microsoft.Storage/storageAccounts/blobServices@2023-05-01' existing = {
  parent: storage
  name: 'default'
}

resource blobContainers 'Microsoft.Storage/storageAccounts/blobServices/containers@2023-05-01' = [for c in containers: {
  parent: blobService
  name: c
  properties: { publicAccess: 'None' }
}]

// Retention rules aren't set here because a Storage management policy is account-wide and a PUT
// would replace any rules already configured on the shared account.

// ------------------------------------------------------------------ Existing Azure Managed Redis (Entra ID auth)
resource redis 'Microsoft.Cache/redisEnterprise@2025-07-01' existing = {
  name: redisName
}

resource redisDatabase 'Microsoft.Cache/redisEnterprise/databases@2025-07-01' existing = {
  parent: redis
  name: 'default'
}

resource redisAccess 'Microsoft.Cache/redisEnterprise/databases/accessPolicyAssignments@2025-07-01' = {
  parent: redisDatabase
  name: 'orchestrator'
  properties: {
    accessPolicyName: 'default'
    user: { objectId: identity.properties.principalId }
  }
}

// ------------------------------------------------------------------ Existing Azure SQL (Entra-only)
resource sqlServer 'Microsoft.Sql/servers@2023-08-01-preview' existing = {
  name: sqlServerName
}

resource sqlDb 'Microsoft.Sql/servers/databases@2023-08-01-preview' existing = {
  parent: sqlServer
  name: sqlDatabaseName
}

// ------------------------------------------------------------------ Existing Service Bus
resource serviceBus 'Microsoft.ServiceBus/namespaces@2022-10-01-preview' existing = {
  name: serviceBusNamespaceName
}

resource postCallQueue 'Microsoft.ServiceBus/namespaces/queues@2022-10-01-preview' existing = {
  parent: serviceBus
  name: postCallQueueName
}

// ------------------------------------------------------------------ Event Grid
resource postCallTopic 'Microsoft.EventGrid/topics@2022-06-15' = {
  name: '${name}-postcall'
  location: location
  tags: tags
  identity: { type: 'SystemAssigned' }
  properties: { inputSchema: 'CloudEventSchemaV1_0', disableLocalAuth: true }
}

resource topicToQueue 'Microsoft.EventGrid/topics/eventSubscriptions@2022-06-15' = {
  parent: postCallTopic
  name: 'to-post-call-queue'
  properties: {
    eventDeliverySchema: 'CloudEventSchemaV1_0'
    destination: { endpointType: 'ServiceBusQueue', properties: { resourceId: postCallQueue.id } }
    retryPolicy: { maxDeliveryAttempts: 30, eventTimeToLiveInMinutes: 1440 }
    deadLetterDestination: {
      endpointType: 'StorageBlob'
      properties: { resourceId: storage.id, blobContainerName: 'eventgrid-deadletter' }
    }
  }
  dependsOn: [ blobContainers ]
}

resource acsTopic 'Microsoft.EventGrid/systemTopics@2022-06-15' existing = {
  name: acsSystemTopicName
}

resource incomingCallSub 'Microsoft.EventGrid/systemTopics/eventSubscriptions@2022-06-15' = if (deployIncomingCallSubscription) {
  parent: acsTopic
  name: 'incoming-call'
  properties: {
    eventDeliverySchema: 'EventGridSchema'
    filter: { includedEventTypes: ['Microsoft.Communication.IncomingCall'] }
    destination: {
      endpointType: 'WebHook'
      properties: {
        endpointUrl: 'https://${app.properties.configuration.ingress.fqdn}/api/events/incoming-call?key=${eventGridWebhookKey}'
        maxEventsPerBatch: 1
      }
    }
    retryPolicy: { maxDeliveryAttempts: 3, eventTimeToLiveInMinutes: 1 } // a ringing call cannot wait long
  }
}

// Recording-ready subscription is the one created in the portal and is intentionally not
// redeclared here, to avoid creating a duplicate Event Grid subscription.

// ------------------------------------------------------------------ Container Apps (orchestrator)
resource caEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${name}-env'
  location: location
  tags: tags
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: { customerId: logs.properties.customerId, sharedKey: logs.listKeys().primarySharedKey }
    }
    zoneRedundant: false
  }
}

var commonEnv = [
  { name: 'ENVIRONMENT', value: environmentName == 'prod' ? 'production' : (environmentName == 'staging' ? 'staging' : 'development') }
  { name: 'KEY_VAULT_URL', value: vault.properties.vaultUri }
  { name: 'MANAGED_IDENTITY_CLIENT_ID', value: identity.properties.clientId }
  { name: 'AZURE_CLIENT_ID', value: identity.properties.clientId }
  { name: 'APPLICATIONINSIGHTS_CONNECTION_STRING', value: appInsights.properties.ConnectionString }
  { name: 'ACS_ENDPOINT', value: 'https://${acs.properties.hostName}' }
  { name: 'ACS_RESOURCE_ID', value: acs.properties.immutableResourceId }
  { name: 'ACS_TRANSFER_TARGET', value: transferTarget }
  { name: 'ACS_TRANSFER_TARGET_TYPE', value: transferTargetType }
  { name: 'ACS_RECORDING_ENABLED', value: string(recordingEnabled) }
  { name: 'SPEECH_REGION', value: speechRegion }
  { name: 'SPEECH_RESOURCE_ID', value: speech.id }
  { name: 'AZURE_OPENAI_ENDPOINT', value: openAi.properties.endpoint }
  { name: 'AZURE_OPENAI_CHAT_DEPLOYMENT', value: chatDeployment }
  { name: 'AZURE_OPENAI_EMBEDDING_ENDPOINT', value: embeddingOpenAi.properties.endpoint }
  { name: 'AZURE_OPENAI_EMBEDDING_DEPLOYMENT', value: embeddingDeployment }
  { name: 'AZURE_OPENAI_EMBEDDING_MODEL', value: embeddingModel }
  { name: 'AZURE_OPENAI_EMBEDDING_DIMENSIONS', value: string(embeddingDimensions) }
  { name: 'SEARCH_ENDPOINT', value: 'https://${search.name}.search.windows.net' }
  { name: 'REDIS_URL', value: 'rediss://${redisHostName}:10000/0' }
  { name: 'REDIS_USE_ENTRA_ID', value: 'true' }
  { name: 'REDIS_ENTRA_PRINCIPAL_ID', value: identity.properties.principalId }
  { name: 'SQL_URL', value: 'mssql+aioodbc://@${sqlServer.properties.fullyQualifiedDomainName}:1433/${sqlDatabaseName}?driver=ODBC+Driver+18+for+SQL+Server&Encrypt=yes' }
  { name: 'SQL_USE_MANAGED_IDENTITY', value: 'true' }
  { name: 'BLOB_ACCOUNT_URL', value: storage.properties.primaryEndpoints.blob }
  { name: 'MESSAGING_EVENTGRID_TOPIC_ENDPOINT', value: postCallTopic.properties.endpoint }
  { name: 'MESSAGING_SERVICEBUS_NAMESPACE', value: '${serviceBus.name}.servicebus.windows.net' }
  { name: 'MESSAGING_POST_CALL_QUEUE', value: postCallQueue.name }
]

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' existing = if (!empty(containerRegistryName)) {
  name: containerRegistryName
}

// The Container App pulls its image with the user-assigned identity: AcrPull must exist first.
resource rAcrPull 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (!empty(containerRegistryName)) {
  scope: registry
  name: guid(resourceGroup().id, containerRegistryName, identity.id, roles.acrPull)
  properties: { principalId: identity.properties.principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.acrPull) }
}

resource app 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${name}-orchestrator'
  location: location
  tags: tags
  dependsOn: [
    rAcrPull
    redisAccess
    rBlob
    rQueue
    rSbSend
    rSbReceive
    rVault
    rSpeech
    rOpenAi
    rEmbeddings
    rSearchData
    rSearchSvc
  ]
  identity: { type: 'UserAssigned', userAssignedIdentities: { '${identity.id}': {} } }
  properties: {
    managedEnvironmentId: caEnv.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: { external: true, targetPort: 8000, transport: 'auto', allowInsecure: false }
      registries: [ { server: containerRegistryServer, identity: identity.id } ]
    }
    template: {
      containers: [
        {
          name: 'orchestrator'
          image: containerImage
          resources: { cpu: json('2.0'), memory: '4Gi' }
          env: concat(commonEnv, [ { name: 'ACS_CALLBACK_BASE_URL', value: 'https://${name}-orchestrator.${caEnv.properties.defaultDomain}' }
            { name: 'MAX_CONCURRENT_CALLS_PER_REPLICA', value: string(callsPerReplica) } ])
          probes: [
            { type: 'Liveness', httpGet: { path: '/health/live', port: 8000 }, periodSeconds: 10, failureThreshold: 3 }
            { type: 'Readiness', httpGet: { path: '/health/ready', port: 8000 }, periodSeconds: 5, failureThreshold: 2 }
            { type: 'Startup', httpGet: { path: '/health/live', port: 8000 }, periodSeconds: 3, failureThreshold: 20 }
          ]
        }
      ]
      scale: {
        minReplicas: minReplicas
        maxReplicas: maxReplicas
        rules: [ { name: 'concurrent-calls', http: { metadata: { concurrentRequests: string(callsPerReplica) } } } ]
      }
    }
  }
}

// ------------------------------------------------------------------ Functions (post-call)
resource funcPlan 'Microsoft.Web/serverfarms@2023-12-01' = {
  name: '${name}-func-plan'
  location: location
  tags: tags
  sku: { name: 'EP1', tier: 'ElasticPremium' }
  kind: 'elastic'
  properties: { reserved: true, maximumElasticWorkerCount: 10 }
}

resource functionApp 'Microsoft.Web/sites@2023-12-01' = {
  name: '${name}-postcall-${take(suffix, 6)}'
  location: location
  tags: tags
  kind: 'functionapp,linux'
  identity: { type: 'UserAssigned', userAssignedIdentities: { '${identity.id}': {} } }
  dependsOn: [ redisAccess, rBlob, rQueue, rSbSend, rSbReceive, rVault, rSpeech, rOpenAi, rEmbeddings, rSearchData, rSearchSvc ]
  properties: {
    serverFarmId: funcPlan.id
    httpsOnly: true
    keyVaultReferenceIdentity: identity.id
    siteConfig: {
      linuxFxVersion: 'Python|3.12'
      minTlsVersion: '1.2'
      ftpsState: 'Disabled'
      appSettings: concat(commonEnv, [
        { name: 'FUNCTIONS_EXTENSION_VERSION', value: '~4' }
        { name: 'FUNCTIONS_WORKER_RUNTIME', value: 'python' }
        { name: 'AzureWebJobsStorage__accountName', value: storage.name }
        { name: 'AzureWebJobsStorage__credential', value: 'managedidentity' }
        { name: 'AzureWebJobsStorage__clientId', value: identity.properties.clientId }
        { name: 'ServiceBusConnection__fullyQualifiedNamespace', value: '${serviceBus.name}.servicebus.windows.net' }
        { name: 'ServiceBusConnection__credential', value: 'managedidentity' }
        { name: 'ServiceBusConnection__clientId', value: identity.properties.clientId }
        { name: 'POST_CALL_QUEUE', value: postCallQueue.name }
        { name: 'POST_CALL_MAX_DELIVERY_COUNT', value: '10' }
        { name: 'ACS_CALLBACK_BASE_URL', value: 'https://${app.properties.configuration.ingress.fqdn}' }
      ])
    }
  }
}

// ------------------------------------------------------------------ RBAC (least privilege)
var principalId = identity.properties.principalId

resource rBlob 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: storage
  name: guid(storage.id, identity.id, roles.blobDataOwner)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.blobDataOwner) }
}
resource rQueue 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: storage
  name: guid(storage.id, identity.id, roles.queueDataContributor)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.queueDataContributor) }
}
resource rSbSend 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: serviceBus
  name: guid(serviceBus.id, identity.id, roles.serviceBusSender)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.serviceBusSender) }
}
resource rSbReceive 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: serviceBus
  name: guid(serviceBus.id, identity.id, roles.serviceBusReceiver)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.serviceBusReceiver) }
}
resource rEgSend 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: postCallTopic
  name: guid(postCallTopic.id, identity.id, roles.eventGridSender)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.eventGridSender) }
}
resource rVault 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: vault
  name: guid(vault.id, identity.id, roles.keyVaultSecretsUser)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.keyVaultSecretsUser) }
}
resource rVaultOperator 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: vault
  name: guid(vault.id, keyVaultSecretsOfficerObjectId, roles.keyVaultSecretsOfficer)
  properties: { principalId: keyVaultSecretsOfficerObjectId, principalType: 'User', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.keyVaultSecretsOfficer) }
}
resource rSpeech 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: speech
  name: guid(speech.id, identity.id, roles.cognitiveServicesUser)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.cognitiveServicesUser) }
}
resource rOpenAi 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: openAi
  name: guid(openAi.id, identity.id, roles.openAiUser)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.openAiUser) }
}
resource rEmbeddings 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (embeddingOpenAiName != openAiName) {
  scope: embeddingOpenAi
  name: guid(embeddingOpenAi.id, identity.id, roles.openAiUser)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.openAiUser) }
}
resource rSearchData 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: search
  name: guid(search.id, identity.id, roles.searchIndexDataContributor)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.searchIndexDataContributor) }
}
resource rSearchSvc 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  scope: search
  name: guid(search.id, identity.id, roles.searchServiceContributor)
  properties: { principalId: principalId, principalType: 'ServicePrincipal', roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', roles.searchServiceContributor) }
}

// ------------------------------------------------------------------ alerts
resource actionGroup 'Microsoft.Insights/actionGroups@2023-01-01' = if (!empty(alertEmail)) {
  name: '${name}-oncall'
  location: 'global'
  properties: {
    groupShortName: 'callcenter'
    enabled: true
    emailReceivers: [ { name: 'oncall', emailAddress: alertEmail, useCommonAlertSchema: true } ]
  }
}

resource dlqAlert 'Microsoft.Insights/metricAlerts@2018-03-01' = if (!empty(alertEmail)) {
  name: '${name}-post-call-dead-letters'
  location: 'global'
  properties: {
    severity: 2
    enabled: true
    scopes: [ serviceBus.id ]
    evaluationFrequency: 'PT5M'
    windowSize: 'PT15M'
    criteria: {
      'odata.type': 'Microsoft.Azure.Monitor.SingleResourceMultipleMetricCriteria'
      allOf: [ {
        name: 'deadletters'
        metricName: 'DeadletteredMessages'
        dimensions: [ { name: 'EntityName', operator: 'Include', values: [ postCallQueue.name ] } ]
        operator: 'GreaterThan'
        threshold: 0
        timeAggregation: 'Maximum'
        criterionType: 'StaticThresholdCriterion'
      } ]
    }
    actions: [ { actionGroupId: actionGroup.id } ]
  }
}

output orchestratorUrl string = 'https://${app.properties.configuration.ingress.fqdn}'
output managedIdentityName string = identity.name
output managedIdentityClientId string = identity.properties.clientId
output managedIdentityPrincipalId string = principalId
output keyVaultName string = vault.name
output keyVaultUri string = vault.properties.vaultUri
output sqlServer string = sqlServer.properties.fullyQualifiedDomainName
output functionAppName string = functionApp.name
output postCallTopicEndpoint string = postCallTopic.properties.endpoint
