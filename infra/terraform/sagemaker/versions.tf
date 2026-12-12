# ADR-0029. Written and validated locally (`make tf-validate`), never applied by this
# repository: `terraform apply` creates resources in the caller's AWS account and needs an
# explicit decision by its owner. State is local by default; configure a backend before
# sharing it.
terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.60, < 7.0"
    }
  }
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      project    = "riskpulse"
      managed_by = "terraform"
    }
  }
}
