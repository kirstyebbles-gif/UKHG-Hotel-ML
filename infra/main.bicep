
@description('Azure region for UK Hospitality Group resources')
param location string = 'uksouth'

@description('Storage account name - must be globally unique')
param storageAccountName string = 'ukhgmlstorage12345'

@description('Storage redundancy configuration')
param storageSku string = 'Standard_LRS'

resource storageAccount 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: storageAccountName
  location: location
  sku: {
    name: storageSku
  }
  kind: 'StorageV2'
  properties: {
    supportsHttpsTrafficOnly: true
    minimumTlsVersion: 'TLS1_2'
    allowBlobPublicAccess: false
    publicNetworkAccess: 'Disabled'
  }
}

output storageAccountResourceId string = storageAccount.id
output storageAccountLocation string = storageAccount.location

