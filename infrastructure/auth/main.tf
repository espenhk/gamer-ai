data "azurerm_client_config" "current" {}
data "azuread_client_config" "current" {}

# Create Azure AD Application
resource "azuread_application" "main" {
  display_name = "sp-${var.project_name}"
  owners       = [data.azuread_client_config.current.object_id]

  required_resource_access {
    resource_app_id = "00000003-0000-0000-c000-000000000000" # Microsoft Graph

    resource_access {
      id   = "e1fe6dd8-ba31-4d61-89e7-88639da4683d" # User.Read
      type = "Scope"
    }

    resource_access {
      id   = "7ab1d382-f21e-4acd-a863-ba3e13f7da61" # Directory.Read.All
      type = "Role"
    }
  }
}

# Create Service Principal
resource "azuread_service_principal" "main" {
  client_id                    = azuread_application.main.client_id
  app_role_assignment_required = false
  owners                       = [data.azuread_client_config.current.object_id]
}

# Add federated credentials for GitHub OIDC
# Federated credential for main branch only: no pull_request or feature-branch
# subjects, so untrusted code cannot obtain a token for this principal.
resource "azuread_application_federated_identity_credential" "github_main" {
  application_id = azuread_application.main.id
  display_name   = "github-actions-main"
  description    = "GitHub Actions - main branch"
  audiences      = ["api://AzureADTokenExchange"]
  issuer         = "https://token.actions.githubusercontent.com"
  subject        = "repo:${var.github_repo}:ref:refs/heads/main"
}

# The project resource group is created here so the role assignment below can
# be scoped to it; the environment stage looks it up as a data source.
resource "azurerm_resource_group" "main" {
  name     = var.resource_group_name
  location = var.location
  tags     = var.common_tags
}

# Contributor on the project resource group only, not the subscription.
resource "azurerm_role_assignment" "contributor" {
  scope                = azurerm_resource_group.main.id
  role_definition_name = "Contributor"
  principal_id         = azuread_service_principal.main.object_id
}
