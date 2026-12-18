output "service_principal_application_id" {
  description = "Application ID of the service principal"
  value       = azuread_application.main.client_id
}

output "service_principal_object_id" {
  description = "Object ID of the service principal"
  value       = azuread_service_principal.main.object_id
}

output "resource_group_name" {
  description = "Project resource group the service principal is scoped to"
  value       = azurerm_resource_group.main.name
}
