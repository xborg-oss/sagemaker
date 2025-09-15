# HuggingFace MLOps Pipeline

This project implements an automated MLOps pipeline for HuggingFace model training and deployment using AWS SageMaker.

## Architecture

1. **Lambda Function**: Triggers SageMaker pipeline execution
2. **SageMaker Pipeline**: Handles data preprocessing, model training, evaluation, and conditional model registration
3. **S3 Storage**: Stores training code and data artifacts
4. **SageMaker Domain**: Provides the execution environment

## Project Structure

```
├── lambda/                     # Lambda function code
│   ├── pipeline_trigger.py     # Main Lambda handler
│   ├── deploy_handler.py       # Model deployment handler
│   ├── deploy_step.py          # Deployment step definition
│   └── requirements.txt        # Lambda dependencies
├── preprocessing.py            # Data preprocessing script
├── train.py                   # Model training script
├── evaluate.py                # Model evaluation script
├── lambda_envvars.txt         # Environment variables
├── deploy_lambda.py           # Lambda deployment script
├── upload_to_s3.py           # S3 upload script
└── README.md                  # This file
```

## Setup Instructions

### 1. Upload Code to S3

First, upload your training code to the S3 bucket:

```bash
python upload_to_s3.py
```

This uploads `preprocessing.py`, `train.py`, and `evaluate.py` to:
`s3://huggingface-mlops-dev-ml-bucket-wwyck6qm-useast2/hugging-face-pipeline-demo/code/`

### 2. Deploy Lambda Function

Deploy the Lambda function that will trigger the pipeline:

```bash
python deploy_lambda.py
```

This will:
- Create the necessary IAM role with required permissions
- Package and deploy the Lambda function
- Set up environment variables from `lambda_envvars.txt`

### 3. Test the Pipeline

Invoke the Lambda function to start the pipeline:

```bash
aws lambda invoke --function-name huggingface-pipeline-trigger --payload '{}' response.json
```

## Environment Variables

The following environment variables are configured in `lambda_envvars.txt`:

- `DOMAIN_ID`: SageMaker Studio domain ID (d-hkyzr5ih8iko)
- `S3_BUCKET`: S3 bucket for artifacts (huggingface-mlops-dev-ml-bucket-wwyck6qm)
- `S3_PREFIX`: S3 prefix for organization (hugging-face-pipeline-demo)
- `SAGEMAKER_ROLE_ARN`: SageMaker execution role ARN

## Pipeline Steps

1. **Data Preprocessing**: 
   - Downloads IMDB dataset
   - Tokenizes text using DistilBERT tokenizer
   - Creates train/validation/test splits
   - Saves processed data to S3

2. **Model Training**:
   - Fine-tunes DistilBERT on IMDB sentiment classification
   - Uses HuggingFace Transformers with PyTorch
   - Saves model artifacts to S3

3. **Model Evaluation**:
   - Evaluates model performance on test set
   - Generates evaluation metrics (accuracy)

4. **Conditional Registration**:
   - Registers model in SageMaker Model Registry if accuracy > threshold
   - Creates model package for deployment

## Key Improvements Made

1. **Error Handling**: Added comprehensive error handling for AWS API calls and missing parameters
2. **Validation Split**: Fixed preprocessing to create proper train/validation/test splits
3. **Performance**: Removed blocking `execution.wait()` from Lambda to prevent timeouts
4. **Logging**: Replaced print statements with proper logging
5. **Client Optimization**: Moved AWS client initialization outside Lambda handler
6. **Resource Naming**: Improved naming conventions with proper separators

## Monitoring

- **CloudWatch Logs**: Monitor Lambda execution and SageMaker pipeline logs
- **SageMaker Console**: Track pipeline execution status and model training progress
- **Model Registry**: View registered models and their approval status

## Troubleshooting

### Common Issues:

1. **Lambda Timeout**: The Lambda function is configured with 15-minute timeout. Pipeline execution is asynchronous.

2. **Missing Dependencies**: Ensure all required packages are installed in the SageMaker execution environment.

3. **S3 Permissions**: Verify that the SageMaker execution role has read/write access to the S3 bucket.

4. **Environment Variables**: Check that all required environment variables are set correctly.

### Debugging:

1. Check CloudWatch logs for the Lambda function
2. Monitor SageMaker pipeline execution in the SageMaker console
3. Verify S3 bucket contents and permissions
4. Ensure the SageMaker domain is active and accessible

## Next Steps

1. **Model Deployment**: Implement automated endpoint deployment after model registration
2. **Monitoring**: Add model performance monitoring and drift detection
3. **CI/CD**: Integrate with GitHub Actions or AWS CodePipeline
4. **Cost Optimization**: Implement spot instances and automatic scaling