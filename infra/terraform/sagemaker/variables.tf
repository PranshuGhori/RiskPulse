variable "region" {
  description = "AWS region for every resource"
  type        = string
}

variable "name_prefix" {
  description = "Prefix of every resource name"
  type        = string
  default     = "riskpulse"
  validation {
    condition     = can(regex("^[a-z0-9-]{3,32}$", var.name_prefix))
    error_message = "lowercase letters, digits and hyphens, 3-32 characters"
  }
}

variable "artifact_retention_days" {
  description = "Days a non-current artifact version is kept before S3 expires it"
  type        = number
  default     = 90
}

variable "keep_images" {
  description = "ECR keeps this many most recent images"
  type        = number
  default     = 10
}

variable "force_destroy" {
  description = "Allow `terraform destroy` to delete a non-empty bucket and repository"
  type        = bool
  default     = false
}
