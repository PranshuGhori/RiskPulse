output "bucket" {
  description = "Artifact bucket: --bucket for `riskpulse sagemaker plan-*`"
  value       = aws_s3_bucket.artifacts.bucket
}

output "repository_url" {
  description = "ECR repository: push the `sagemaker` image target here, tag immutably"
  value       = aws_ecr_repository.model.repository_url
}

output "execution_role_arn" {
  description = "SageMaker execution role: --role-arn for `riskpulse sagemaker plan-*`"
  value       = aws_iam_role.sagemaker.arn
}
