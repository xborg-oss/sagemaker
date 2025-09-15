#!/usr/bin/env python3
"""
Script to deploy the Lambda function for SageMaker pipeline trigger
"""
import boto3
import zipfile
import os
import json
from pathlib import Path

def create_lambda_package():
    """Create deployment package for Lambda function"""
    lambda_dir = Path("../lambda")
    package_path = "lambda_deployment_package.zip"
    
    with zipfile.ZipFile(package_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Add Lambda function files
        for file_path in lambda_dir.glob("*.py"):
            zipf.write(file_path, file_path.name)
        
        # Add requirements if needed (for layers)
        if (lambda_dir / "requirements.txt").exists():
            zipf.write(lambda_dir / "requirements.txt", "requirements.txt")
    
    print(f"Lambda package created: {package_path}")
    return package_path

def deploy_lambda_function():
    """Deploy or update Lambda function"""
    lambda_client = boto3.client('lambda')
    iam_client = boto3.client('iam')
    
    function_name = "huggingface-pipeline-trigger"
    role_name = "huggingface-lambda-execution-role"
    
    # Read environment variables
    with open("lambda_envvars.txt", "r") as f:
        env_vars = {}
        for line in f:
            if line.strip() and not line.startswith("#"):
                key, value = line.strip().split(" ", 1)
                env_vars[key] = value
    
    # Create IAM role if it doesn't exist
    try:
        role_response = iam_client.get_role(RoleName=role_name)
        role_arn = role_response['Role']['Arn']
        print(f"Using existing role: {role_arn}")
    except iam_client.exceptions.NoSuchEntityException:
        # Create role
        assume_role_policy = {
            "Version": "2012-10-17",
            "Statement": [
                {
                    "Effect": "Allow",
                    "Principal": {"Service": "lambda.amazonaws.com"},
                    "Action": "sts:AssumeRole"
                }
            ]
        }
        
        role_response = iam_client.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(assume_role_policy),
            Description="Execution role for HuggingFace pipeline Lambda"
        )
        role_arn = role_response['Role']['Arn']
        
        # Attach policies
        policies = [
            "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole",
            "arn:aws:iam::aws:policy/AmazonSageMakerFullAccess"
        ]
        
        for policy_arn in policies:
            iam_client.attach_role_policy(RoleName=role_name, PolicyArn=policy_arn)
        
        print(f"Created new role: {role_arn}")
    
    # Create deployment package
    package_path = create_lambda_package()
    
    # Read the package
    with open(package_path, 'rb') as f:
        zip_content = f.read()
    
    try:
        # Try to update existing function
        response = lambda_client.update_function_code(
            FunctionName=function_name,
            ZipFile=zip_content
        )
        
        # Update environment variables
        lambda_client.update_function_configuration(
            FunctionName=function_name,
            Environment={'Variables': env_vars},
            Timeout=900  # 15 minutes
        )
        
        print(f"Updated existing Lambda function: {function_name}")
        
    except lambda_client.exceptions.ResourceNotFoundException:
        # Create new function
        response = lambda_client.create_function(
            FunctionName=function_name,
            Runtime='python3.9',
            Role=role_arn,
            Handler='pipeline_trigger.lambda_handler',
            Code={'ZipFile': zip_content},
            Description='Trigger SageMaker pipeline for HuggingFace model training',
            Timeout=900,  # 15 minutes
            MemorySize=512,
            Environment={'Variables': env_vars}
        )
        
        print(f"Created new Lambda function: {function_name}")
    
    # Clean up
    os.remove(package_path)
    
    return response['FunctionArn']

if __name__ == "__main__":
    try:
        function_arn = deploy_lambda_function()
        print(f"Lambda function deployed successfully: {function_arn}")
        print("\nTo test the function, run:")
        print(f"aws lambda invoke --function-name huggingface-pipeline-trigger --payload '{{}}' response.json")
    except Exception as e:
        print(f"Deployment failed: {e}")