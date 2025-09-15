import json
import boto3
import logging
from botocore.exceptions import ClientError

# Initialize client outside handler for reuse
sm_client = boto3.client("sagemaker")
logger = logging.getLogger()
logger.setLevel(logging.INFO)

def lambda_handler(event, context):
    """Deploy SageMaker model as endpoint"""
    try:

        # Validate required event parameters
        required_params = ["model_name", "model_package_arn", "endpoint_config_name", 
                          "endpoint_name", "endpoint_instance_type", "role"]
        
        for param in required_params:
            if param not in event:
                raise KeyError(f"Missing required parameter: {param}")
        
        model_name = event["model_name"]
        model_package_arn = event["model_package_arn"]
        endpoint_config_name = event["endpoint_config_name"]
        endpoint_name = event["endpoint_name"]
        endpoint_instance_type = event["endpoint_instance_type"]
        role = event["role"]
        
        logger.info(f"Creating model: {model_name}")

        container = {"ModelPackageName": model_package_arn}

        create_model_response = sm_client.create_model(
            ModelName=model_name, 
            ExecutionRoleArn=role, 
            Containers=[container]
        )
        logger.info(f"Model created: {create_model_response['ModelArn']}")

        create_endpoint_config_response = sm_client.create_endpoint_config(
            EndpointConfigName=endpoint_config_name,
            ProductionVariants=[
                {
                    "InstanceType": endpoint_instance_type,
                    "InitialVariantWeight": 1,
                    "InitialInstanceCount": 1,
                    "ModelName": model_name,
                    "VariantName": "AllTraffic",
                }
            ],
        )
        logger.info(f"Endpoint config created: {create_endpoint_config_response['EndpointConfigArn']}")

        create_endpoint_response = sm_client.create_endpoint(
            EndpointName=endpoint_name, 
            EndpointConfigName=endpoint_config_name
        )
        logger.info(f"Endpoint creation started: {create_endpoint_response['EndpointArn']}")

        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Endpoint creation started successfully",
                "endpoint_arn": create_endpoint_response['EndpointArn']
            }),
            "other_key": "example_value",
        }
        
    except KeyError as e:
        logger.error(f"Missing parameter: {e}")
        return {
            "statusCode": 400,
            "body": json.dumps(f"Missing parameter: {e}")
        }
    except ClientError as e:
        logger.error(f"AWS API error: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps(f"AWS API error: {e.response['Error']['Message']}")
        }
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        return {
            "statusCode": 500,
            "body": json.dumps(f"Unexpected error: {str(e)}")
        }
