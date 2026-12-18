variable "project_name" {
  description = "Name of the project"
  type        = string
  default     = "tmnf"
}

variable "github_repo" {
  description = "GitHub repository (owner/name) whose main branch may log in via OIDC. Must match the current repo name: subjects do not follow renames."
  type        = string
  default     = "espenhk/gamer-ai"
}

variable "resource_group_name" {
  description = "Project resource group created here and used as the role-assignment scope. Must equal rg-<project_name> of the environment stage."
  type        = string
  default     = "rg-game"
}

variable "location" {
  description = "Azure region for the resource group"
  type        = string
  default     = "centralindia"
}

variable "common_tags" {
  description = "Tags applied to the resource group and, via the environment stage, all resources. Supply from an untracked terraform.tfvars."
  type        = map(string)
  default     = {}
}
