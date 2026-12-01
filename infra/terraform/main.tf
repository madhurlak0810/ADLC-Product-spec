# Launch footprint: one managed Kubernetes cluster in one US region, plus a GPU node pool.
# Modules are placeholders; fill in once EKS vs GKE is chosen.

terraform {
  required_version = ">= 1.6"
}

variable "env" { type = string }            # dev | staging | production
variable "region" { default = "us-east-1" }

# module "network"     { source = "./modules/network" }
# module "cluster"     { source = "./modules/eks" ... }          # services + runners
# module "gpu_pool"    { source = "./modules/gpu-node-pool" ... }  # on-demand at launch
# module "postgres"    { source = "./modules/rds-postgres" ... }   # + pgvector
# module "redis"       { source = "./modules/elasticache" ... }
# module "object_store"{ source = "./modules/s3" ... }
# module "kafka"       { source = "./modules/redpanda" ... }
# module "clickhouse"  { source = "./modules/clickhouse" ... }
# module "vault"       { source = "./modules/vault" ... }
# Per-tenant VPC deploys (Scale+) reuse these modules with a tenant-scoped state file.
